import argparse, json, cv2, numpy as np, torch, mediapipe as mp
from model import BiLSTMClassifier

ap = argparse.ArgumentParser()
ap.add_argument("--ckpt", required=True)
ap.add_argument("--labels", required=True)
ap.add_argument("--window", type=int, default=60)
a = ap.parse_args()

ck = torch.load(a.ckpt, map_location="cpu")
model = BiLSTMClassifier(ck["in_dim"], ck["hidden"], ck["layers"], ck["num_classes"])
model.load_state_dict(ck["model"]); model.eval()
idx2lbl = {v:k for k, v in json.load(open(a.labels)).items()}

mp_hol = mp.solutions.holistic
hol = mp_hol.Holistic(model_complexity=1)
cap = cv2.VideoCapture(0)


def per_frame_feats(res):
    feats = []
    for hand in [res.left_hand_landmarks, res.right_hand_landmarks]:
        if hand: feats += [c for lm in hand.landmark for c in (lm.x, lm.y, lm.z)]
        else: feats += [np.nan] * 63
    if res.pose_world_landmarks:
        p = res.pose_world_landmarks.landmark
        for i in [11, 12, 13, 14, 15, 16]:
            feats += [p[i].x, p[i].y, p[i].z]
    else: feats += [np.nan] * 18
    v = np.array(feats, dtype=np.float32)
    v = np.nan_to_num(v, nan=0.0)
    return v


buf = []
text_line = ""
dev = "mps" if torch.backends.mps.is_available() else ("cuda" if torch.cuda.is_available() else "cpu")
model.to(dev)

while True:
    ok, frame = cap.read()
    if not ok: break
    rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    res = hol.process(rgb)

    buf.append(per_frame_feats(res))
    if len(buf) >= a.window:
        x = np.stack(buf[-a.window:], axis=0)  # T x F
        mu, sigma = x.mean(0), x.std(0) + 1e-6
        x = (x - mu) / sigma
        x = torch.tensor(x, dtype=torch.float32).unsqueeze(0).to(dev)
        mask = torch.ones((1, a.window), dtype=torch.bool).to(dev)
        with torch.no_grad():
            pred = model(x, mask).argmax(dim=-1).item()
        word = idx2lbl[pred]
        text_line = (text_line + " " + word).strip()
        buf = []

    cv2.putText(frame, text_line[-60:], (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
    cv2.imshow("ASL to Text (demo)", frame)
    if cv2.waitKey(1) & 0xFF == 27: break  # ESC

cap.release(); hol.close(); cv2.destroyAllWindows()
