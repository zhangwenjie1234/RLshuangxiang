from attackers.vflbase import BaseVFL

class Attacker(BaseVFL):
    def __init__(self, args, entire_model, train_dataset, test_dataset):
        super().__init__(args, entire_model, train_dataset, test_dataset)