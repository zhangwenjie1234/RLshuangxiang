import numpy as np
import torch
from opacus.accountants.analysis import rdp as rdp_analysis


class PrivacyMonitor:
    def __init__(
        self,
        num_parties,
        sample_rate,
        delta=1e-5,
        mechanism='gaussian',
        use_dim_amplification=False,
        verbose=True,
        progress_interval=100,
    ):
        self.enabled = True
        self.delta = delta
        self.sample_rate = sample_rate
        self.mechanism = mechanism
        self.num_parties = num_parties
        self.use_dim_amplification = use_dim_amplification
        self.verbose = verbose
        self.progress_interval = progress_interval

        self.alphas = np.array([
            1.1, 1.2, 1.3, 1.5, 1.7, 2.0, 2.5, 3.0, 3.5, 4.0, 5.0, 6.0,
            8.0, 10.0, 13.0, 16.0, 20.0, 25.0, 32.0, 45.0, 64.0, 90.0,
            128.0, 256.0, 512.0, 1024.0,
        ])

        self.rdp_history = np.zeros((num_parties, len(self.alphas)))
        self.noise_factor = np.sqrt(2 * np.log(1.25 / delta))

        self.steps_since_last_check = 0
        self.last_avg_eps = 0.0
        self.laplace_history = [[] for _ in range(num_parties)]

    def _accumulate_release(self, eps_list, q_sparse_list=None, steps=1):
        if not self.enabled:
            return None, None

        q_data = self.sample_rate
        last_q_total = None
        last_safe_nm = None

        for i, eps in enumerate(eps_list):
            if eps < 1e-9:
                continue

            if self.mechanism == 'gaussian':
                raw_nm = self.noise_factor / eps
                safe_nm = max(min(raw_nm, 500.0), 0.01)
                # Sparsification after noising is treated as post-processing here,
                # so only data subsampling participates in privacy amplification.
                q_dim = q_sparse_list[i] if q_sparse_list is not None else 1.0
                q_total = q_data * q_dim if self.use_dim_amplification else q_data
                q_total = max(q_total, 1e-7)

                single_step_rdp = rdp_analysis.compute_rdp(
                    q=q_total,
                    noise_multiplier=safe_nm,
                    steps=steps,
                    orders=self.alphas,
                )
                self.rdp_history[i] += single_step_rdp
                last_q_total = q_total
                last_safe_nm = safe_nm

            elif self.mechanism == 'laplace':
                pass

        return last_q_total, last_safe_nm

    def _maybe_print_progress(self, q_total, safe_nm):
        if not self.verbose or self.progress_interval <= 0:
            return
        if self.steps_since_last_check <= 0:
            return
        if self.steps_since_last_check % self.progress_interval != 0:
            return

        shown_q = 0.0 if q_total is None else q_total
        shown_nm = 0.0 if safe_nm is None else safe_nm
        print(
            f">>> [RDP-核算进度] 已运行: {self.steps_since_last_check} 步 | "
            f"最近 q_total: {shown_q:.5f} | nm: {shown_nm:.2f}"
        )

    def step(self, eps_list, q_sparse_list=None, steps=1):
        q_total, safe_nm = self._accumulate_release(
            eps_list,
            q_sparse_list=q_sparse_list,
            steps=steps,
        )
        self.steps_since_last_check += steps
        self._maybe_print_progress(q_total, safe_nm)

    def compose(self, release_specs, steps=1):
        if not self.enabled:
            return

        last_q_total = None
        last_safe_nm = None
        for eps_list, q_sparse_list in release_specs:
            q_total, safe_nm = self._accumulate_release(
                eps_list,
                q_sparse_list=q_sparse_list,
                steps=steps,
            )
            if q_total is not None:
                last_q_total = q_total
            if safe_nm is not None:
                last_safe_nm = safe_nm

        self.steps_since_last_check += steps
        self._maybe_print_progress(last_q_total, last_safe_nm)

    def get_avg_spent(self, force=False):
        if not self.enabled:
            return 0.0

        if not force and self.steps_since_last_check < 20:
            return self.last_avg_eps

        total_eps = 0.0
        for i in range(self.num_parties):
            eps_at_alphas = self.rdp_history[i] + (
                np.log(1.0 / self.delta) / (self.alphas - 1)
            )
            total_eps += np.min(eps_at_alphas)

        self.last_avg_eps = total_eps / self.num_parties
        return self.last_avg_eps

    def report(self):
        print(f"\n{'=' * 20} Ada-VFed RDP (Sampled) Report {'=' * 20}")
        avg_eps = self.get_avg_spent(force=True)
        for i in range(self.num_parties):
            eps_at_alphas = self.rdp_history[i] + (
                np.log(1.0 / self.delta) / (self.alphas - 1)
            )
            print(f"  Party {i}: Cumulative eps = {np.min(eps_at_alphas):.4f} (at delta={self.delta})")
        print(f"  [System Average]: Avg eps = {avg_eps:.4f}")
        print("=" * 68 + "\n")
