# utils.py — Shared helpers: label maps, dataset class, compute_metrics
#

import torch
from sklearn.metrics import accuracy_score, f1_score

# ---------------------------------------------------------------------------
# Genre list — fixed order ensures reproducible label ↔ id mapping
# ---------------------------------------------------------------------------

GENRES = [
    "children",
    "comics_graphic",
    "fantasy_paranormal",
    "history_biography",
    "mystery_thriller_crime",
    "poetry",
    "romance",
    "young_adult",
]

NUM_LABELS = len(GENRES)                                         # 8
label2id   = {label: idx for idx, label in enumerate(GENRES)}   # {'children': 0, ...}
id2label   = {idx: label for idx, label in enumerate(GENRES)}   # {0: 'children', ...}


# ---------------------------------------------------------------------------
# Dataset class — identical to MyDataset in the starter notebook
# ---------------------------------------------------------------------------

class MyDataset(torch.utils.data.Dataset):
    def __init__(self, encodings, labels):
        self.encodings = encodings
        self.labels    = labels

    def __getitem__(self, idx):
        item = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        item["labels"] = torch.tensor(self.labels[idx])
        return item

    def __len__(self):
        return len(self.labels)


# ---------------------------------------------------------------------------
# compute_metrics — returns accuracy AND weighted F1 (Task 4 requirement)
# ---------------------------------------------------------------------------

def compute_metrics(pred):
    labels = pred.label_ids
    preds  = pred.predictions.argmax(-1)
    return {
        "accuracy": accuracy_score(labels, preds),
        "f1":       f1_score(labels, preds, average="weighted"),
    }
