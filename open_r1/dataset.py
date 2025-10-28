from torch.utils.data import Dataset

import utils


class PairedDataset(Dataset):
    def __init__(self, pair_data_path):
        self.data = utils.read_jsonl(pair_data_path)

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        ann = self.data[idx]

        new_ann = {}
        for k, v in ann["generate_ann"].items():
            new_ann[f"generate_{k}"] = v
        for k, v in ann["understand_ann"].items():
            new_ann[f"understand_{k}"] = v
        new_ann["similarity"] = ann["similarity"]
        
        return new_ann