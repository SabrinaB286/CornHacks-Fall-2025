"""
Fetch a subset of WLASL by label (gloss) into data/raw/<label>/...
Tries multiple known metadata URLs; falls back cleanly with a helpful error.

Usage:
  python scripts/fetch_wlasl_subset.py --labels hello no yes stop sorry please help banana --max-samples 120 --out data/raw
"""

import argparse, json, pathlib, random, urllib.request, urllib.error
from urllib.parse import urlparse

# Known metadata locations (some repos move; we try several)
TRY_URLS = [
    # class list with instances/urls (older path)
    "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/wlasl_class_list.json",
    # cleaned annotations (newer; contains 'instances' w/ url + split)
    "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/cleaned_annot.json",
    # community mirrors (extra safety)
    "https://raw.githubusercontent.com/MarinYoung459/WLASL/master/start_kit/cleaned_annot.json",
]


def fetch_json(url):
    try:
        with urllib.request.urlopen(url, timeout=30) as r:
            return json.loads(r.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raise RuntimeError(f"{urlparse(url).path} -> HTTP {e.code}")
    except Exception as e:
        raise RuntimeError(f"Fetch failed for {url}: {e}")


def load_wlasl():
    last_err = None
    for url in TRY_URLS:
        try:
            data = fetch_json(url)
            return data, url
        except Exception as e:
            last_err = e
    raise SystemExit(f"Could not fetch WLASL metadata from any known URL.\nLast error: {last_err}\n"
                     "If you are offline, connect and retry. Otherwise, use the YouTube helper script.")


def ensure_mp4(url: str) -> str:
    # Some entries are Google Drive IDs or non-mp4—just return as-is; we'll normalize later with ffmpeg
    return url


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True, help="Labels (glosses) to download, e.g. hello banana")
    ap.add_argument("--split", default="all", choices=["all", "train", "val", "test"], help="Split filter")
    ap.add_argument("--max-samples", type=int, default=120)
    ap.add_argument("--out", default="data/raw")
    args = ap.parse_args()

    out_root = pathlib.Path(args.out)
    out_root.mkdir(parents=True, exist_ok=True)

    data, src_url = load_wlasl()
    print(f"[wlasl] Loaded metadata from: {src_url}")

    labels = set(x.lower() for x in args.labels)

    # Two schema variants:
    # - class_list: list of { 'gloss': str, 'instances': [ {'url':..., 'split':...}, ... ] }
    # - cleaned_annot: list of { 'gloss': str, 'instances': [ {'url':..., 'split':...}, ... ] }
    # We normalize to the same shape.
    entries = []
    if isinstance(data, list) and data and isinstance(data[0], dict) and "gloss" in data[0]:
        entries = data
    elif isinstance(data, dict) and "annotations" in data:
        entries = data["annotations"]
    else:
        raise SystemExit("Unrecognized WLASL JSON schema; please update TRY_URLS list to a valid metadata file.")

    matched = [e for e in entries if e.get("gloss", "").lower() in labels]
    print(f"[wlasl] Found {len(matched)} requested labels out of {len(entries)} entries.")

    total = 0
    for e in matched:
        gloss = e["gloss"].lower()
        inst = e.get("instances", []) or e.get("videos", [])
        # Standardize fields
        items = []
        for it in inst:
            url = it.get("url") or it.get("video_url")
            split = (it.get("split") or it.get("subset") or "train").lower()
            if not url:
                continue
            if args.split != "all" and split != args.split:
                continue
            items.append(ensure_mp4(url))

        if not items:
            print(f"[wlasl] No clips for '{gloss}' with split='{args.split}'")
            continue

        random.shuffle(items)
        limit = min(args.max_samples, len(items))
        label_dir = out_root / gloss
        label_dir.mkdir(parents=True, exist_ok=True)

        for i, url in enumerate(items[:limit]):
            name = f"{gloss}_{i:04d}.mp4"
            dst = label_dir / name
            if dst.exists():
                continue
            print(f"[↓] {gloss}: {url}")
            try:
                urllib.request.urlretrieve(url, dst)
                total += 1
            except Exception as e:
                print(f"   ✗ failed: {e}")

    print(f"[wlasl] Done. Downloaded {total} files into: {out_root}")


if __name__ == "__main__":
    main()
