import argparse, json, os, torch, torch.nn as nn
from torch.utils.data import DataLoader, WeightedRandomSampler
from collections import Counter
from dataset import SequenceFolder, collate
from tqdm import tqdm


# -------- Model --------
class BiLSTMClassifier(nn.Module):

    def __init__(self, in_dim, hidden=256, num_classes=7, num_layers=2):
        super().__init__()
        self.lstm = nn.LSTM(in_dim, hidden, num_layers=num_layers,
                            batch_first=True, bidirectional=True)
        self.fc = nn.Linear(hidden * 2, num_classes)

    def forward(self, x, mask=None):
        out, _ = self.lstm(x)  # B x T x 2H
        if mask is None:
            pooled = out.mean(1)
        else:
            m = mask.float().unsqueeze(-1)
            pooled = (out * m).sum(1) / (m.sum(1) + 1e-6)
        return self.fc(pooled)


def train_epoch(model, loader, crit, opt, dev):
    model.train()
    running = 0.0
    for x, y, m in loader:
        x, y, m = x.to(dev), y.to(dev), m.to(dev)
        # sanitize features to avoid NaN/Inf explosions
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        x = torch.clamp(x, -10, 10)

        opt.zero_grad()
        logits = model(x, m)
        loss = crit(logits, y)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        opt.step()
        running += loss.item()
    return running / max(1, len(loader))


@torch.no_grad()
def eval_epoch(model, loader, crit, dev):
    model.eval()
    running, correct, total = 0.0, 0, 0
    for x, y, m in loader:
        x, y, m = x.to(dev), y.to(dev), m.to(dev)
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        logits = model(x, m)
        loss = crit(logits, y)
        running += loss.item()
        pred = logits.argmax(1)
        correct += (pred == y).sum().item()
        total += y.size(0)
    return running / max(1, len(loader)), correct / max(1, total)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--train", required=True)
    ap.add_argument("--val", required=True)
    ap.add_argument("--feats", default="data/features")
    ap.add_argument("--labels", default="labels.json")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=2)
    ap.add_argument("--save", default="runs/bilstm_balanced.pt")
    a = ap.parse_args()

    dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")

    # Datasets
    train_ds = SequenceFolder(a.train, a.feats, a.labels)
    val_ds = SequenceFolder(a.val, a.feats, a.labels)

    # Dynamically infer input feature size from the first sample
    if len(train_ds) == 0:
        raise RuntimeError("Train split has 0 usable items after filtering.")
    sample_x, _, _ = train_ds[0]
    in_dim = sample_x.shape[-1]  # <-- will be 144 with current extractor

    # Balanced sampler to handle class imbalance
    counts = Counter([lbl for _, lbl in train_ds.df.values])
    w_per_item = [1.0 / counts[lbl] for _, lbl in train_ds.df.values]
    sampler = WeightedRandomSampler(w_per_item, num_samples=len(w_per_item), replacement=True)

    tr = DataLoader(train_ds, batch_size=a.batch, sampler=sampler, collate_fn=collate, num_workers=2)
    val = DataLoader(val_ds, batch_size=a.batch, shuffle=False, collate_fn=collate, num_workers=2)

    label2idx = json.load(open(a.labels))
    num_classes = len(label2idx)

    model = BiLSTMClassifier(in_dim=in_dim, hidden=a.hidden, num_classes=num_classes, num_layers=a.layers).to(dev)

    # Weighted loss (inverse frequency)
    inv = {v:k for k, v in label2idx.items()}
    train_lbls = [row[1] for row in train_ds.df.values]
    counts = Counter(train_lbls)
    weights = torch.tensor([1.0 / max(1, counts.get(inv[i], 1)) for i in range(num_classes)], dtype=torch.float)
    crit = nn.CrossEntropyLoss(weight=weights.to(dev))
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)

    for epoch in range(1, a.epochs + 1):
        tl = train_epoch(model, tr, crit, opt, dev)
        vl, va = eval_epoch(model, val, crit, dev)
        print(f"Epoch {epoch:02d} | train loss {tl:.4f} | val acc {va:.4f}")

    os.makedirs(os.path.dirname(a.save), exist_ok=True)
    torch.save({
        "model": model.state_dict(),
        "in_dim": in_dim,
        "hidden": a.hidden,
        "layers": a.layers,
        "num_classes": num_classes
    }, a.save)
    print(f"Saved checkpoint to {a.save}")


if __name__ == "__main__":
    main()
