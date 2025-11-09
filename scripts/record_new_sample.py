# scripts/record_new_sample.py
import cv2, os, time, argparse, pathlib

ap = argparse.ArgumentParser()
ap.add_argument("--label", required=True, help="sign label (e.g. hello)")
ap.add_argument("--count", type=int, default=10)
ap.add_argument("--seconds", type=float, default=2.0)
ap.add_argument("--out", default="data/raw")
a = ap.parse_args()

dst = pathlib.Path(a.out) / a.label
dst.mkdir(parents=True, exist_ok=True)

cap = cv2.VideoCapture(0)
if not cap.isOpened():
    raise SystemExit("Camera not available")

print(f"Press SPACE to record {a.count} clips for '{a.label}', {a.seconds:.1f}s each. ESC to quit.")
w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
fourcc = cv2.VideoWriter_fourcc(*"mp4v")

for i in range(a.count):
    while True:
        ok, frame = cap.read()
        if not ok: break
        cv2.putText(frame, f"[{a.label}] Press SPACE to record clip {i+1}/{a.count}",
                    (20, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
        cv2.imshow("Recorder", frame)
        k = cv2.waitKey(1)
        if k == 27: cap.release(); cv2.destroyAllWindows(); raise SystemExit()
        if k == 32:
            fn = dst / f"{a.label}_{int(time.time())}.mp4"
            out = cv2.VideoWriter(str(fn), fourcc, 25.0, (w, h))
            t0 = time.time()
            while time.time() - t0 < a.seconds:
                ok, f = cap.read()
                if not ok: break
                out.write(f)
                cv2.imshow("Recorder", f)
                if cv2.waitKey(1) == 27: break
            out.release()
            print("Saved:", fn)
            break

cap.release()
cv2.destroyAllWindows()
print("Done.")
