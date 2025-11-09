# scripts/export_wlasl_with_fiftyone.py
# Download WLASL via FiftyOne and export videos into data/raw/<label>/...
# Usage examples:
#   python scripts/export_wlasl_with_fiftyone.py --labels hello no yes stop sorry please help banana --per-class 120
#   python scripts/export_wlasl_with_fiftyone.py --labels banana --splits train val --per-class 200

import argparse, pathlib, shutil, os, random
import fiftyone as fo
import fiftyone.zoo as foz


def ensure_dir(p: pathlib.Path):
    p.mkdir(parents=True, exist_ok=True)


def copy_video(src, dst):
    ensure_dir(dst.parent)
    if not pathlib.Path(src).exists():
        return False
    if not dst.exists():
        shutil.copy(src, dst)
    return True


def collect_for_split(split, wanted_labels, per_class, out_root):
    print(f"[wlasl] loading split '{split}' (this may download once and cache)...")
    dataset = foz.load_zoo_dataset("wlasl", split=split, dataset_dir=None, overwrite=False)
    # Filter by wanted labels
    view = dataset.match({"ground_truth.label": {"$in": wanted_labels}})
    # Build per-label buckets
    buckets = {lbl: [] for lbl in wanted_labels}
    for s in view:
        lbl = s.ground_truth.label
        if lbl in buckets:
            buckets[lbl].append(s)

    # Shuffle and take up to per_class
    total = 0
    for lbl, samples in buckets.items():
        random.shuffle(samples)
        keep = samples[:per_class]
        for i, s in enumerate(keep):
            src = s.filepath  # path to video on disk
            dst = pathlib.Path(out_root) / lbl / f"{lbl}_{split}_{i:04d}{pathlib.Path(src).suffix or '.mp4'}"
            if copy_video(src, dst):
                total += 1
    dataset.delete()  # free handle; cached media remains
    return total


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True, help="labels to export, e.g. hello banana")
    ap.add_argument("--per-class", type=int, default=120, help="max videos per label per split")
    ap.add_argument("--splits", nargs="+", default=["train", "val", "test"], help="which splits to pull")
    ap.add_argument("--out", default="data/raw", help="export root")
    args = ap.parse_args()

    wanted = [x.lower() for x in args.labels]
    out_root = pathlib.Path(args.out)
    ensure_dir(out_root)

    # FiftyOne needs a backing DB; it will spin up an embedded one automatically.
    fo.config.default_dataset_dir = str(pathlib.Path(".") / ".fo-datasets")
    fo.config.default_app_port = 5151

    total = 0
    for split in args.splits:
        total += collect_for_split(split, wanted, args.per_class, out_root)

    print(f"[wlasl] exported {total} files into '{out_root}'.")
    print("Next: repair/normalize, extract features, stratify, train.")


if __name__ == "__main__":
    main()
