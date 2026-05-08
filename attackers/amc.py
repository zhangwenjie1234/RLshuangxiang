import os
import random
import time
import torch
from torch import nn
from .pmc import Attacker as CompletionAttacker
from .pmc import Flatten
import utils.datasets as datasets


class CompletionMLP(nn.Module):
    """Completion model: inference head on top of frozen bottom embeddings."""

    def __init__(self, input_size, num_classes, hidden=512):
        super().__init__()
        self.net = nn.Sequential(
            Flatten(),
            nn.Linear(input_size, hidden),
            nn.BatchNorm1d(hidden),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.ReLU(),
            nn.Dropout(p=0.3),
            nn.Linear(hidden // 2, num_classes),
        )

    def forward(self, x):
        return self.net(x)


class Attacker(CompletionAttacker):
    """
    Active Model Completion (AMC) attack.

    Training phase (already implemented in vflbase.py):
      - MaliciousSGD optimizer amplifies passive model gradients so that
        the bottom-model embeddings encode more label information.

    Attack phase (here):
      1. Knowledge distillation from the active model (teacher).
         The active model sees all parties' embeddings and provides soft labels.
      2. Train per-party completion models to match the teacher's soft labels
         via KL divergence (distillation loss), plus CE on auxiliary real labels.
      3. Train a joint completion model on concatenated multi-party embeddings.
    """

    def __init__(self, args, model, train_dataset, test_dataset):
        super().__init__(args, model, train_dataset, test_dataset)

    def attack(self, init=False):
        attack_t0 = time.time()
        print(
            "[AMC] attack() | init={} | epoch={} | batch={}".format(
                init,
                getattr(self, 'epoch', -1) + 1,
                getattr(self, 'batch_idx', -1) + 1,
            )
        )

        all_batches = sorted(
            [f for f in os.listdir(self.data_dir) if f.endswith(".pt")]
        )
        if len(all_batches) == 0:
            print("[AMC] No cached batches found.")
            return

        # --- 1. Load all cached data into memory (once) ---
        all_emb = {i: [] for i in range(self.args.num_passive)}
        all_labels = []

        for batch_file in all_batches:
            batch_data = torch.load(
                os.path.join(self.data_dir, batch_file), map_location="cpu"
            )
            emb, labels = self._unpack_cached_batch(batch_data)
            for i in range(self.args.num_passive):
                all_emb[i].append(emb[i].float())
            all_labels.append(labels)

        for i in range(self.args.num_passive):
            all_emb[i] = torch.cat(all_emb[i], dim=0)
        all_labels = torch.cat(all_labels, dim=0)
        total_samples = all_labels.size(0)
        num_classes = datasets.datasets_classes[self.args.dataset]

        print("[AMC] Loaded {} samples, {} classes.".format(total_samples, num_classes))

        # --- 2. Train / held-out split ---
        rng = random.Random(self.args.completion_aux_seed)
        indices = list(range(total_samples))
        rng.shuffle(indices)

        if self.args.completion_aux_num_labels > 0:
            num_labeled = min(total_samples, self.args.completion_aux_num_labels)
        else:
            num_labeled = min(
                total_samples,
                max(1, int(total_samples * self.args.completion_aux_ratio))
            )

        train_idx = indices[num_labeled:]
        heldout_idx = indices[:num_labeled]

        # --- 3. Prepare data ---
        def _to(tensor, idx):
            return tensor[idx].to(self.device)

        # Training data
        x_train = [
            _to(all_emb[i], train_idx) for i in range(self.args.num_passive)
        ]
        y_train = _to(all_labels, train_idx)

        # Held-out (auxiliary) data for fine-tuning
        x_aux = [
            _to(all_emb[i], heldout_idx) for i in range(self.args.num_passive)
        ]
        y_aux = _to(all_labels, heldout_idx)

        print(
            "[AMC] Train: {} | Aux (held-out for eval): {}".format(
                len(train_idx), len(heldout_idx)
            )
        )

        # --- 4. Generate teacher soft labels from the active model ---
        print("[AMC] Generating teacher soft labels from active model...")
        teacher_logits_list = []
        teacher_soft_list = []
        for start in range(0, len(train_idx), 1024):
            end = min(start + 1024, len(train_idx))
            batch_concat = torch.cat([x_train[i][start:end] for i in range(self.args.num_passive)], dim=1)
            with torch.no_grad():
                logits = self.model.active(batch_concat)
                soft = torch.softmax(logits / 2.0, dim=1)  # temperature=2 for distillation
            teacher_logits_list.append(logits.cpu())
            teacher_soft_list.append(soft.cpu())

        teacher_soft_labels = torch.cat(teacher_soft_list, dim=0).to(self.device)

        # --- 5. Training ---
        criterion_ce = nn.CrossEntropyLoss()
        criterion_kl = nn.KLDivLoss(reduction='batchmean')

        def train_model(model, x_train_tensor, x_aux_tensor, name):
            """Train a single completion model with knowledge distillation."""
            optimizer = torch.optim.AdamW(
                model.parameters(), lr=0.001, weight_decay=1e-4
            )
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
                optimizer, T_max=80
            )
            model.train()
            best_acc = 0.0
            patience = 10
            no_improve = 0

            batch_size = min(512, len(train_idx))
            num_batches = (len(train_idx) + batch_size - 1) // batch_size

            for epoch in range(100):
                perm = torch.randperm(len(train_idx))
                total_loss = 0.0

                for b in range(num_batches):
                    start = b * batch_size
                    end = min(start + batch_size, len(train_idx))
                    idx = perm[start:end]

                    bx = x_train_tensor[idx]
                    by = y_train[idx]
                    b_teacher = teacher_soft_labels[idx]

                    # Forward
                    pred = model(bx)

                    # Distillation loss (KL against teacher soft labels)
                    loss_distill = criterion_kl(
                        torch.log_softmax(pred, dim=1), b_teacher
                    )
                    # CE loss against real labels
                    loss_ce = criterion_ce(pred, by)

                    loss = loss_distill + loss_ce

                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
                    optimizer.step()

                    total_loss += loss.item()

                scheduler.step()

                # Evaluate on held-out auxiliary set
                model.eval()
                with torch.no_grad():
                    acc = (
                        model(x_aux_tensor)
                        .argmax(dim=1)
                        .eq(y_aux)
                        .float()
                        .mean()
                        .item()
                    )

                if (epoch + 1) % 20 == 0 or epoch == 0:
                    print(
                        "  [AMC] {} Epoch {}/100 | Loss: {:.4f} | Acc: {:.2f}%".format(
                            name, epoch + 1,
                            total_loss / max(1, num_batches),
                            100.0 * acc,
                        )
                    )

                if acc > best_acc:
                    best_acc = acc
                    no_improve = 0
                else:
                    no_improve += 1
                    if no_improve >= patience:
                        print(
                            "  [AMC] {} early stop at epoch {} (best: {:.2f}%)".format(
                                name, epoch + 1, 100.0 * best_acc
                            )
                        )
                        break

            return 100.0 * best_acc

        # --- 6. Train per-party completion models ---
        tot_acc = []
        for party_id in range(self.args.num_passive):
            input_dim = all_emb[party_id].size(1)
            model = CompletionMLP(input_dim, num_classes).to(self.device)

            x_aux_tensor = x_aux[party_id]
            x_train_tensor = x_train[party_id]

            print("[AMC] Training party {} | input_dim={}".format(party_id, input_dim))
            acc = train_model(model, x_train_tensor, x_aux_tensor,
                              "Party {}".format(party_id))
            tot_acc.append(acc)
            print(
                "Average Attack Accuracy of Passive {} (Held-out Test Set): {:.2f}%".format(
                    party_id, acc
                )
            )

        # --- 7. Train joint multi-party model ---
        joint_dim = sum(all_emb[i].size(1) for i in range(self.args.num_passive))
        joint_model = CompletionMLP(joint_dim, num_classes).to(self.device)

        x_train_joint = torch.cat(x_train, dim=1)
        x_aux_joint = torch.cat(x_aux, dim=1)

        print(
            "[AMC] Training joint model | input_dim={}".format(joint_dim)
        )
        joint_acc = train_model(joint_model, x_train_joint, x_aux_joint,
                                "Joint")
        print(
            "[AMC Enhanced] Joint multi-party model accuracy: {:.2f}%".format(joint_acc)
        )
        tot_acc.append(joint_acc)

        self.metrics.attack_acc.append(tot_acc)
        self.metrics.write()
        print("[AMC] attack() finished in {:.2f}s.".format(time.time() - attack_t0))
