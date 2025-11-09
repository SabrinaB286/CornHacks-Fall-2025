import argparse, json, torch
from torch.utils.data import DataLoader
from dataset import SequenceFolder, collate
from model import BiLSTMClassifier
from sklearn.metrics import classification_report


def load_model(ckpt_path):
    ck = torch.load(ckpt_path, map_location="cpu")
    m = BiLSTMClassifier(ck["in_dim"], ck["hidden"], ck["layers"], ck["num_classes"])
    m.load_state_dict(ck["model"]); m.eval()
    return m, ck


ap = argparse.ArgumentParser()
ap.add_argument("--test", required=True); ap.add_argument("--feats", required=True)
ap.add_argument("--labels", required=True); ap.add_argument("--ckpt", required=True)
ap.add_argument("--max_len", type=int, default=120)
a = ap.parse_args()

m, meta = load_model(a.ckpt)
ds = SequenceFolder(a.test, a.feats, a.labels, a.max_len)
dl = DataLoader(ds, batch_size=64, shuffle=False, collate_fn=collate)

dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
m.to(dev)
ys, ps = [], []
with torch.no_grad():
    for x, y, mask in dl:
        x, mask = x.to(dev), mask.to(dev)
        pred = m(x, mask).argmax(dim=-1).cpu().tolist()
        ys += y.tolist(); ps += pred
idx2lbl = {v:k for k, v in json.load(open(a.labels)).items()}
print(classification_report(ys, ps, target_names=[idx2lbl[i] for i in range(len(idx2lbl))]))
