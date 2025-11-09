#!/usr/bin/env python3
"""
Normalize raw videos to MP4/H.264 yuv420p @ 25fps in-place.

Input tree:
  data/raw/<label>/*.mp4|*.mov|*.webm|...

Output:
  Replaces each file with a normalized MP4.
"""

import argparse, pathlib, subprocess


def run(cmd):
    subprocess.run(cmd, check=True)


def normalize(video: pathlib.Path):
    fixed = video.with_suffix(".fixed.mp4")
    cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-i", str(video),
        "-vf", "scale=640:-2,fps=25",
        "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
        "-c:a", "aac", "-b:a", "128k",
        str(fixed)
    ]
    try:
        run(cmd)
        fixed.replace(video.with_suffix(".mp4"))
    except Exception as e:
        print(" ffmpeg failed:", video, e)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="data/raw")
    args = ap.parse_args()

    root = pathlib.Path(args.root)
    vids = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in {".mp4", ".mov", ".webm", ".mkv", ".m4v"}]
    print(f"[repair] normalizing {len(vids)} files under {root}")
    for v in vids:
        normalize(v)


if __name__ == "__main__":
    main()
