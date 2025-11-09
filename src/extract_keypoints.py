import argparse, os, pathlib, numpy as np, pandas as pd, cv2, mediapipe as mp
from tqdm import tqdm

POSE_IDXS = [11, 12, 13, 14, 15, 16]


def _impute_norm(arr):
    col_mean = np.nanmean(arr, axis=0)
    inds = np.where(np.isnan(arr))
    arr[inds] = np.take(col_mean, inds[1])
    mu = arr.mean(0); sig = arr.std(0) + 1e-6
    return (arr - mu) / sig


def extract_from_video(vpath, fps=25):
    cap = cv2.VideoCapture(vpath)
    ok, _ = cap.read()
    if not ok:
        cap.release()
        raise RuntimeError(f"No frames read from {vpath}")
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0)

    hol = mp.solutions.holistic.Holistic(model_complexity=1)
    frames = []
    while True:
        ok, frame = cap.read()
        if not ok: break
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        res = hol.process(rgb)
        feats = []
        for hand in [res.left_hand_landmarks, res.right_hand_landmarks]:
            if hand: feats += [c for lm in hand.landmark for c in (lm.x, lm.y, lm.z)]
            else: feats += [np.nan] * 63
        if res.pose_world_landmarks:
            p = res.pose_world_landmarks.landmark
            for i in POSE_IDXS:
                feats += [p[i].x, p[i].y, p[i].z]
        else: feats += [np.nan] * len(POSE_IDXS) * 3
        frames.append(feats)
    cap.release(); hol.close()
    arr = np.array(frames, dtype=np.float32)
    return _impute_norm(arr)


def _run(split_csv, out_root, fps):
    df = pd.read_csv(split_csv)
    out_root = pathlib.Path(out_root); out_root.mkdir(parents=True, exist_ok=True)
    feats_dir = out_root / pathlib.Path(split_csv).stem
    feats_dir.mkdir(parents=True, exist_ok=True)
    bad_log = open(feats_dir.parent / f"{feats_dir.name}_bad.txt", "w")
    kept = 0
    for vpath, label in tqdm(df.values, desc=split_csv):
        try:
            arr = extract_from_video(vpath, fps=fps)
            base = pathlib.Path(vpath).with_suffix(".npz").name
            np.savez_compressed(feats_dir / base, x=arr, y=label, src=vpath)
            kept += 1
        except Exception as e:
            print(f"[skip] {vpath} -> {e}")
            bad_log.write(f"{vpath}\t{e}\n")
    bad_log.close()
    print(f"Saved {kept} sequences to {feats_dir}. Skipped list in {feats_dir.parent}/{feats_dir.name}_bad.txt")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--splits", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--fps", type=int, default=25)
    args = ap.parse_args()
    for name in ["train", "val", "test"]:
        _run(os.path.join(args.splits, f"{name}.csv"), args.out, args.fps)
