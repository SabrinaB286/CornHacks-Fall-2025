# scripts/search_ytdlp_v2.py
# Multi-query YouTube pull for a single label with dedupe + normalization.

import argparse, pathlib, subprocess, shlex, sys

# Keep simple flags; --no-call-home is deprecated in yt-dlp
YTDLP = ["yt-dlp", "--no-warnings", "--quiet", "--no-overwrites"]


def run(cmd):
    print(">", " ".join(shlex.quote(c) for c in cmd))
    return subprocess.run(cmd, check=True)


DEFAULT_QUERY_TEMPLATES = [
    "ASL {label}",
    "{label} ASL",
    "how to sign {label}",
    "sign for {label} ASL",
    "{label} in ASL",
    "ASL sign language {label}",
    "ASL vocabulary {label}",
    "American Sign Language {label}",
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--label", required=True, help="target label (folder name), e.g. banana")
    ap.add_argument("--target", type=int, default=80, help="desired total clips for this label")
    ap.add_argument("--max-secs", type=int, default=15, help="skip videos longer than this")
    ap.add_argument("--queries", nargs="*", help="override/add queries (strings)")
    ap.add_argument("--out", default="data/raw", help="output root")
    ap.add_argument("--include-shorts", action="store_true", help="include 'shorts' variations")
    args = ap.parse_args()

    label = args.label.strip().lower()
    outdir = pathlib.Path(args.out) / label
    outdir.mkdir(parents=True, exist_ok=True)

    # Archive file prevents re-downloads across runs
    archive = outdir.parent / ".archive" / f"{label}.txt"
    archive.parent.mkdir(parents=True, exist_ok=True)

    # Build query list
    queries = []
    base = args.queries if args.queries else [t.format(label=label) for t in DEFAULT_QUERY_TEMPLATES]
    queries.extend(base)
    if args.include_shorts:
        queries.extend([q + " shorts" for q in base] + [f"{label} sign shorts", f"ASL {label} shorts"])

    # One search can return duplicates; we rely on %(id)s and --download-archive to dedupe
    fmt = "bv*[ext=mp4][height<=720][filesize<60M]/bv*[ext=webm][height<=720][filesize<60M]/b"

    # Count existing mp4s before downloading
    def count_mp4():
        return len(list(outdir.glob("*.mp4")))

    total_before = count_mp4()
    want = max(args.target - total_before, 0)
    if want <= 0:
        print(f"[info] already have >= {args.target} files for '{label}'")
        sys.exit(0)

    for q in queries:
        if count_mp4() >= args.target:
            break
        # pull up to 100 per query; archive + ID template handles dedupe
        query = f"ytsearch100:{q}"
        tmpl = str(outdir / f"{label}_%(id)s.%(ext)s")
        cmd = YTDLP + [
            "-f", fmt,
            "--download-archive", str(archive),
            "--match-filter", f"duration <= {args.max_secs}",
            "-o", tmpl,
            query,
        ]
        try:
            run(cmd)
        except subprocess.CalledProcessError:
            # keep going; some searches may fail
            pass

    # Normalize everything to MP4/H.264/yuv420p @ 25fps
    print("[normalize] MP4/H.264 @ 25fps")
    for f in sorted(outdir.glob("*")):
        if f.suffix.lower() != ".mp4":
            fixed = f.with_suffix(".mp4")
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error", "-i", str(f),
                "-vf", "scale=640:-2,fps=25",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
                "-c:a", "aac", "-b:a", "128k",
                str(fixed)
            ]
            try:
                run(cmd); f.unlink(missing_ok=True)
            except Exception:
                continue
        else:
            # ensure fps for mp4 too
            fixed = f.with_name(f.stem + "_fixed.mp4")
            cmd = [
                "ffmpeg", "-y", "-loglevel", "error", "-i", str(f),
                "-vf", "fps=25",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
                "-c:a", "aac", "-b:a", "128k",
                str(fixed)
            ]
            try:
                run(cmd); fixed.replace(f)
            except Exception:
                pass

    print(f"[done] {label}: {count_mp4()} files in {outdir}")


if __name__ == "__main__":
    main()
