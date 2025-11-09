import argparse, json, numpy as np, torch
from model import BiLSTMClassifier
from extract_keypoints import extract_from_video  # local import (no package)

ap = argparse.ArgumentParser()
ap.add_argument("--video", required=True)
ap.add_argument("--ckpt", required=True)
ap.add_argument("--labels", required=True)
ap.add_argument("--max_len", type=int, default=120)
ap.add_argument("--out", default=None)
a = ap.parse_args()

ck = torch.load(a.ckpt, map_location="cpu")
model = BiLSTMClassifier(ck["in_dim"], ck["hidden"], ck["layers"], ck["num_classes"])
model.load_state_dict(ck["model"]); model.eval()

seq = extract_from_video(a.video, fps=25)
T, F = seq.shape
if T >= a.max_len: seq = seq[:a.max_len]
else: seq = np.pad(seq, ((0, a.max_len - T), (0, 0)))
x = torch.tensor(seq, dtype=torch.float32).unsqueeze(0)  # 1 x T x F
mask = torch.zeros((1, a.max_len), dtype=torch.bool); mask[0,:min(T, a.max_len)] = True
with torch.no_grad():
    pred = model(x, mask).argmax(dim=-1).item()

idx2lbl = {v:k for k, v in json.load(open(a.labels)).items()}
word = idx2lbl[pred]
print(word)
if a.out:
    with open(a.out, "w") as f: f.write(word + "\n")
