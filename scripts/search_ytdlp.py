# scripts/search_ytdlp.py
# Usage:
#   python scripts/search_ytdlp.py --label banana --n 40
#   python scripts/search_ytdlp.py --label hello --n 60 --max-secs 12
#
# Downloads into data/raw/<label>/... and normalizes to MP4/H.264 25fps.

import argparse, pathlib, subprocess, shlex, sys, os

YTDLP = ["yt-dlp", "--no-warnings", "--no-call-home", "--quiet"]


def run(cmd):
    return subprocess.run(cmd, check=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="target label, e.g. banana")
    ap.add_argument("--n", type=int, default=40, help="how many videos to try")
    ap.add_argument("--max-secs", type=int, default=15, help="skip videos longer than this")
    ap.add_argument("--out", default="data/raw", help="output root")
    args = ap.parse_args()

    outdir = pathlib.Path(args.out) / args.label.lower()
    outdir.mkdir(parents=True, exist_ok=True)

    # yt-dlp search query – tweak keywords if you want
    query = f"ytsearch{args.n}:ASL sign language {args.label} sign"
    tmpl = str(outdir / f"{args.label.lower()}_%(id)s.%(ext)s")

    # 1) Download best small MP4 or webm, restrict duration
    cmd = YTDLP + [
        "-f", "bv*[ext=mp4][height<=720][filesize<50M]/bv*[ext=webm][height<=720][filesize<50M]/b",
        "--match-filter", f"duration <= {args.max_secs}",
        "-o", tmpl,
        query,
    ]
    print("Downloading:", " ".join(shlex.quote(c) for c in cmd))
    run(cmd)

    # 2) Normalize everything to MP4/H.264/yuv420p @ 25fps
    print("Normalizing to MP4/H.264 25fps…")
    for f in sorted(outdir.glob("*")):
        if f.suffix.lower() != ".mp4":
            # re-mux / transcode to .mp4
            fixed = f.with_suffix(".mp4")
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error", "-i", str(f),
                "-vf", "scale=640:-2,fps=25",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
                "-c:a", "aac", "-b:a", "128k",
                str(fixed)
            ]
            try:
                run(cmd)
                f.unlink(missing_ok=True)
            except Exception:
                continue
        else:
            # ensure fps/format even for mp4 sources
            fixed = f.with_name(f.stem + "_fixed.mp4")
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error", "-i", str(f),
                "-vf", "fps=25",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
                "-c:a", "aac", "-b:a", "128k",
                str(fixed)
            ]
            try:
                run(cmd)
                fixed.replace(f)
            except Exception:
                pass

    print(f"Done. Files in {outdir}")


if __name__ == "__main__":
    main()
