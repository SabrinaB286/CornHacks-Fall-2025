import argparse, json, random, pathlib, pandas as pd

ap = argparse.ArgumentParser()
ap.add_argument("--raw-dir", required=True)
ap.add_argument("--out-dir", required=True)
ap.add_argument("--train", type=float, default=0.8)
ap.add_argument("--val", type=float, default=0.1)
ap.add_argument("--test", type=float, default=0.1)
args = ap.parse_args()

raw = pathlib.Path(args.raw_dir)
paths = []
for ext in ("*.mp4", "*.mov", "*.mkv", "*.avi"):
    paths += list(raw.rglob(ext))

rows = []
for p in paths:
    # expects raw/<label>/<video>
    label = p.parent.name
    rows.append((str(p), label))

if not rows:
    raise SystemExit(f"No videos found under {raw}. Expected raw/<label>/<clip>.mp4")

random.shuffle(rows)
n = len(rows)
ntr = int(n * args.train)
nv = int(n * args.val)
splits = {"train": rows[:ntr], "val": rows[ntr:ntr + nv], "test": rows[ntr + nv:]}

out = pathlib.Path(args.out_dir); out.mkdir(parents=True, exist_ok=True)
for name, items in splits.items():
    pd.DataFrame(items, columns=["video_path", "label"]).to_csv(out / f"{name}.csv", index=False)

labels = sorted({lbl for _, lbl in rows})
with open("labels.json", "w") as f:
    json.dump({lbl:i for i, lbl in enumerate(labels)}, f, indent=2)

print(f"Wrote splits to {out} and labels.json with {len(labels)} classes")
