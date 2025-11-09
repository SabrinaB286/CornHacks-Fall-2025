# scripts/ingest_feedback.py
import json, pathlib, shutil

LOG = pathlib.Path("feedback/logs/corrections.jsonl")
CLIPS = pathlib.Path("feedback/clips")
RAW = pathlib.Path("data/raw")

seen = set()
if not LOG.exists():
    print("No feedback yet."); exit(0)

for line in LOG.read_text().splitlines():
    if not line.strip(): continue
    rec = json.loads(line)
    cid = rec.get("clip_id"); label = rec.get("correct", "").strip().lower()
    if not cid or not label: continue
    if cid in seen: continue
    src = CLIPS / f"{cid}.mp4"
    if not src.exists(): continue
    dst_dir = RAW / label
    dst_dir.mkdir(parents=True, exist_ok=True)
    dst = dst_dir / f"{label}_{cid}.mp4"
    shutil.copy(src, dst)
    seen.add(cid)

print(f"Ingested {len(seen)} corrected clips into {RAW}. Re-extract and retrain next.")
