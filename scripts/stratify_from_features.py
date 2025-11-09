#!/usr/bin/env python3
"""
Stratify NPZ feature files into train/val/test CSVs.

- Reads *.npz under --feats
- Infers label from filename stem before the first "_" (e.g. "hello_12.npz" -> "hello")
- Uses labels.json (if present) to map label name -> index; otherwise builds an index on the fly
- --val / --test accept either PER-CLASS COUNTS (int >=1) OR RATIOS (0<r<1)
- Caps per-class with --max-per-class (optional)
- Writes CSVs with columns: path,label  (paths are repo-relative)

Usage examples:
  # 80/10/10 split by ratio, cap at 70 per class
  python scripts/stratify_from_features.py --feats data/features --out data/splits --val 0.1 --test 0.1 --max-per-class 70

  # 6 val, 6 test per class (rest to train)
  python scripts/stratify_from_features.py --feats data/features --out data/splits --val 6 --test 6
"""
import argparse, json, random
from pathlib import Path
from collections import defaultdict, Counter


def load_label_map(labels_json: Path | None, names) -> dict:
    # return name->idx
    if labels_json and labels_json.exists():
        j = json.loads(labels_json.read_text())
        name2idx = {k:int(v) for k, v in j.items()}  # keys are names, values are indices (as strings)
        return name2idx
    # build deterministic map if labels.json missing
    uniq = sorted(set(names))
    return {name:i for i, name in enumerate(uniq)}


def is_ratio(x: float) -> bool:
    return 0.0 < x < 1.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--feats", required=True, help="folder containing *.npz")
    ap.add_argument("--out", required=True, help="output folder for CSVs")
    ap.add_argument("--labels", default="labels.json", help="labels.json (optional)")
    ap.add_argument("--max-per-class", type=int, default=0, help="cap per class (0 = no cap)")
    ap.add_argument("--val", type=float, required=True, help="val ratio (0<r<1) OR per-class count (>=1)")
    ap.add_argument("--test", type=float, required=True, help="test ratio (0<r<1) OR per-class count (>=1)")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    feats_dir = Path(args.feats)
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    labels_json = Path(args.labels)

    # collect files
    files = sorted(str(p) for p in feats_dir.rglob("*.npz"))
    if not files:
        raise SystemExit(f"No NPZ files found under {feats_dir}")

    # infer names from stem prefix
    name_to_files = defaultdict(list)
    all_names = []
    for f in files:
        stem = Path(f).stem
        if "_" in stem:
            name = stem.split("_", 1)[0]
        else:
            name = stem
        name_to_files[name].append(f)
        all_names.append(name)

    # load/build name->idx
    name2idx = load_label_map(labels_json, all_names)

    random.seed(args.seed)
    train_rows, val_rows, test_rows = [], [], []

    for name, flist in name_to_files.items():
        flist = list(flist)
        random.shuffle(flist)

        total = len(flist)
        cap = args.max_per_class if args.max_per_class and args.max_per_class > 0 else total
        cap = min(cap, total)

        # compute val/test counts
        if is_ratio(args.val):
            n_val = max(1, int(round(cap * args.val)))
        else:
            n_val = int(args.val)

        if is_ratio(args.test):
            n_test = max(1, int(round(cap * args.test)))
        else:
            n_test = int(args.test)

        # clamp if over-allocated
        n_val = max(0, min(n_val, cap))
        n_test = max(0, min(n_test, cap - n_val))
        n_train = max(0, cap - n_val - n_test)

        sel = flist[:cap]
        val_set = sel[:n_val]
        test_set = sel[n_val:n_val + n_test]
        train_set = sel[n_val + n_test:]

        idx = name2idx[name]

        train_rows += [(p, idx) for p in train_set]
        val_rows += [(p, idx) for p in val_set]
        test_rows += [(p, idx) for p in test_set]

        print(f"[class] {name:<8} | total {total:<3} => train {len(train_set):<3} val {len(val_set):<3} test {len(test_set):<3}")

    # write CSVs (repo-relative paths)
    def rel(p: str) -> str:
        try:
            return str(Path(p))
        except Exception:
            return p

    def write_csv(rows, out_path: Path):
        out_path.write_text("path,label\n" + "\n".join(f"{rel(p)},{lbl}" for p, lbl in rows))

    write_csv(train_rows, out_dir / "train.csv")
    write_csv(val_rows, out_dir / "val.csv")
    write_csv(test_rows, out_dir / "test.csv")

    def summarize(rows, name):
        c = Counter(lbl for _, lbl in rows)
        print(f"[split] {name}: {len(rows)} rows  | per-class = {dict(sorted(c.items()))}")

    summarize(train_rows, "train")
    summarize(val_rows, "val")
    summarize(test_rows, "test")

    # if we built a map (no labels.json), also emit one for future consistency
    if not labels_json.exists():
        idx2name = {v:k for k, v in name2idx.items()}
        # server expects {"hello":"0", ...} (name->string index)
        name2idx_str = {k:str(v) for k, v in name2idx.items()}
        labels_json.write_text(json.dumps(name2idx_str, indent=2))
        print(f"[info] wrote {labels_json} (name->index)")


if __name__ == "__main__":
    main()
