# scripts/fetch_wlasl_raw.py
import argparse, json, os, pathlib, re, time, urllib.request
from urllib.parse import urlparse

# WLASL public metadata (v0.3). We read it straight from GitHub raw:
WLASL_JSON = "https://raw.githubusercontent.com/dxli94/WLASL/master/start_kit/WLASL_v0.3.json"


def safe_name(s: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", s.strip().lower())


def download(url: str, out_path: pathlib.Path, retries=3):
    out_path.parent.mkdir(parents=True, exist_ok=True)
    for k in range(retries):
        try:
            with urllib.request.urlopen(url, timeout=30) as r, open(out_path, "wb") as f:
                f.write(r.read())
            return True
        except Exception as e:
            if k == retries - 1:
                print(f"[skip] {url} -> {e}")
                return False
            time.sleep(1.5)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--labels", nargs="+", required=True,
                    help="WLASL glosses to pull, e.g., hello thanks yes no please sorry")
    ap.add_argument("--per-class", type=int, default=30, help="max clips per class")
    ap.add_argument("--out", default="data/raw", help="output root dir")
    args = ap.parse_args()

    print("Fetching WLASL metadata…")
    with urllib.request.urlopen(WLASL_JSON) as r:
        meta = json.load(r)

    target = set([s.strip().lower() for s in args.labels])
    found = 0
    total_downloaded = 0

    for entry in meta:
        gloss = entry.get("gloss", "").strip().lower()
        if gloss not in target:
            continue
        clips = entry.get("instances", [])
        picked = 0
        for inst in clips:
            url = inst.get("url") or inst.get("video_url")
            if not url:
                continue
            # Some entries are Google Drive or dead links; we only keep http(s)
            if not url.startswith("http"):
                continue
            # Use an index so we don't rely on remote filenames
            idx = inst.get("instance_id") or inst.get("id") or picked
            fname = f"{safe_name(gloss)}_{safe_name(str(idx))}.mp4"
            out = pathlib.Path(args.out) / safe_name(gloss) / fname
            if out.exists():
                picked += 1
                if picked >= args.per_class:
                    break
                continue
            ok = download(url, out)
            if ok:
                picked += 1
                total_downloaded += 1
                print(f"[ok] {gloss}: {out}")
            if picked >= args.per_class:
                break
        found += 1

    print(f"\nDone. Downloaded {total_downloaded} files into {args.out}")
    print("If some labels show few clips, that’s normal—some URLs are dead. You can rerun later to top up.")


if __name__ == "__main__":
    main()
