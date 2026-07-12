import csv
from pathlib import Path
from tgb.linkproppred.dataset import LinkPropPredDataset

OUT = Path("data/tgb/tgbl-wiki-v2/events.csv")
OUT.parent.mkdir(parents=True, exist_ok=True)

dataset = LinkPropPredDataset(name="tgbl-wiki-v2", root="data/tgb", preprocess=True)
d = dataset.full_data

with OUT.open("w", newline="", encoding="utf-8") as f:
    w = csv.writer(f)
    w.writerow(["src", "dst", "ts", "split"])
    n = len(d["sources"])
    for i in range(n):
        split = "train" if dataset.train_mask[i] else ("val" if dataset.val_mask[i] else "test")
        w.writerow([int(d["sources"][i]), int(d["destinations"][i]), int(d["timestamps"][i]), split])

print("wrote", OUT, "rows:", n)