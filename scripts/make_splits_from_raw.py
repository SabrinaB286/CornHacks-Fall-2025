#!/usr/bin/env python3
"""
Build stratified train/val CSVs from RAW videos in data/raw/<label>/*.mp4

Outputs:
  data/splits_raw/train.csv
  data/splits_raw/val.csv

CSV columns: path,label
"""
import argparse, csv, pathlib, random, json
from collections import defaultdict


def write_csv(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        w = csv.writer(f); w.writerow(["path", "label"]); w.writerows(rows)
    print(f"[split] {path} -> {len(rows)} rows")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw")
    ap.add_argument("--out", default="data/splits_raw")
    ap.add_argument("--val", type=float, default=0.15)
    ap.add_argument("--max-per-class", type=int, default=0)  # 0 = no cap
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    root = pathlib.Path(args.root)
    vids = sorted([p for p in root.rglob("*.mp4") if p.is_file()])
    if not vids:
        raise SystemExit(f"No MP4 files under {root}. Run your downloader or repair script first.")

    # infer label from parent folder name
    buckets = defaultdict(list)
    for v in vids:
        lbl = v.parent.name.lower()
        buckets[lbl].append(v)

    # keep labels.json in sync
    labs_path = pathlib.Path("labels.json")
    labs = json.loads(labs_path.read_text()) if labs_path.exists() else {}
    changed = False
    for lbl in sorted(buckets):
        if lbl not in labs:
            labs[lbl] = max(labs.values(), default=-1) + 1
            changed = True
    if changed:
        labs_path.write_text(json.dumps(labs, indent=2))
        print(f"[labels] wrote {labs_path}")

    rng = random.Random(args.seed)
    train_rows, val_rows = [], []
    for lbl, items in buckets.items():
        rng.shuffle(items)
        if args.max_per_class > 0:
            items = items[:args.max_per_class]
        n = len(items)
        n_val = max(1 if n >= 5 else 0, int(round(n * args.val)))
        n_train = max(0, n - n_val)
        idx = labs[lbl]
        train_rows += [[str(p), idx] for p in items[:n_train]]
        val_rows += [[str(p), idx] for p in items[n_train:n_train + n_val]]
        print(f"[class] {lbl:>7} | total {n:3d} -> train {n_train:3d} val {n_val:3d}")

    out = pathlib.Path(args.out)
    write_csv(train_rows, out / "train.csv")
    write_csv(val_rows, out / "val.csv")


if __name__ == "__main__":
    main()
