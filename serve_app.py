# serve_app.py
# Flask app to record/upload a short video, extract keypoints, and predict a sign.

import os, sys, json, time, traceback, subprocess, logging
from pathlib import Path
from typing import Tuple, List

import numpy as np
import torch
import cv2
from flask import Flask, request, jsonify, render_template_string

# ---- logging: show our INFO logs in the console
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)

# ---- project paths / imports
ROOT = Path(__file__).resolve().parent
sys.path.append(str(ROOT))
sys.path.append(str(ROOT / "src"))  # so "from model import BiLSTMClassifier" works

from model import BiLSTMClassifier  # your training model in src/model.py

# ---- mediapipe
import mediapipe as mp
mp_holistic = mp.solutions.holistic

# ---------------------- app globals ----------------------
app = Flask(__name__)
app.logger.setLevel(logging.INFO)

MODEL_PATH = str(ROOT / "runs" / "bilstm_balanced.pt")  # adjust if different
LABELS_PATH = str(ROOT / "labels.json")

DEVICE = "mps" if torch.backends.mps.is_available() else "cpu"
MODEL = None
IDX2LBL = None
IN_DIM = None

SEQ_LEN = 48  # frames per clip at inference (trim/pad)
FPS = 25  # target fps during extraction
HIDDEN = 128  # must match training


# ----------------- labels / checkpoint helpers -----------------
def load_labels(labels_path: str) -> dict:
    with open(labels_path, "r") as f:
        lab = json.load(f)
    if not isinstance(lab, dict) or not lab:
        raise RuntimeError("labels.json is empty or invalid")
    return {int(v): k for k, v in lab.items()}  # idx -> label


def _patch_state_keys(state: dict) -> dict:
    # allow checkpoints saved with "fc.*" vs "cls.*"
    if any(k.startswith("fc.") for k in state.keys()) and not any(k.startswith("cls.") for k in state.keys()):
        patched = {}
        for k, v in state.items():
            nk = "cls." + k.split("fc.", 1)[1] if k.startswith("fc.") else k
            patched[nk] = v
        return patched
    return state


def infer_input_dim_from_checkpoint(_state: dict, fallback: int=192) -> int:
    # we use a robust default; the runtime shim will pad/trim to this
    return fallback


def safe_load_model(path: str) -> Tuple[torch.nn.Module, dict, int]:
    app.logger.info("Loading model from %s ...", path)
    if not os.path.exists(path):
        raise RuntimeError(f"Model file not found: {path}")
    state = torch.load(path, map_location="cpu")
    if isinstance(state, dict) and "state_dict" in state:
        state = state["state_dict"]
    state = _patch_state_keys(state)

    idx2lbl = load_labels(LABELS_PATH)
    in_dim = infer_input_dim_from_checkpoint(state, fallback=192)
    num_classes = len(idx2lbl)

    model = BiLSTMClassifier(in_dim=in_dim, hidden=HIDDEN, num_classes=num_classes)
    missing, unexpected = model.load_state_dict(state, strict=False)
    app.logger.info("Checkpoint loaded (strict=False) | missing=%s | unexpected=%s", list(missing), list(unexpected))
    model.eval().to(DEVICE)
    return model, idx2lbl, in_dim


# ----------------- video ➜ keypoints ➜ features -----------------
def _landmarks_to_array(results, use_z=False) -> np.ndarray:
    """
    Return fixed-length vector per frame:
      pose: 33, left hand: 21, right hand: 21 landmarks
    Each landmark -> (x,y[,z]); missing are zero-padded.
    """

    def pack(lm_list, n_expected, use_z=False):
        ch = 3 if use_z else 2
        out = np.zeros(n_expected * ch, dtype=np.float32)
        if lm_list:
            for i, lm in enumerate(lm_list.landmark[:n_expected]):
                j = i * ch
                out[j] = lm.x
                out[j + 1] = lm.y
                if use_z:
                    out[j + 2] = lm.z
        return out

    pose = pack(results.pose_landmarks, 33, use_z)
    lh = pack(results.left_hand_landmarks, 21, use_z)
    rh = pack(results.right_hand_landmarks, 21, use_z)
    return np.concatenate([pose, lh, rh]).astype(np.float32)  # (D,)


def extract_clip_features(video_path: str, target_fps: int=FPS, use_z: bool=False) -> np.ndarray:
    """
    Returns features of shape (T, D). Raises RuntimeError with a clear message on failure.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video (OpenCV): {video_path}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    stride = max(1, int(round(src_fps / float(target_fps))))
    frames: List[np.ndarray] = []

    with mp_holistic.Holistic(
        static_image_mode=False, model_complexity=1, smooth_landmarks=True,
        enable_segmentation=False, refine_face_landmarks=False
    ) as holistic:
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if (i % stride) != 0:
                i += 1
                continue
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            res = holistic.process(rgb)
            vec = _landmarks_to_array(res, use_z=use_z)  # fixed D
            frames.append(vec)
            i += 1

    cap.release()
    if not frames:
        raise RuntimeError("No frames processed; try recording closer, with hands visible")
    feats = np.stack(frames, axis=0)  # (T, D)
    if not np.any(feats):
        raise RuntimeError("No landmarks detected; try better lighting/closer framing")
    return feats


def pad_or_trim_sequence(x: np.ndarray, T: int) -> np.ndarray:
    t, d = x.shape
    if t == T: return x
    if t > T:
        start = (t - T) // 2
        return x[start:start + T]
    pad = np.repeat(x[-1:], T - t, axis=0)
    return np.concatenate([x, pad], axis=0)


def adapt_feature_dim(x: np.ndarray, expected_d: int) -> np.ndarray:
    t, d = x.shape
    if d == expected_d: return x
    if d > expected_d: return x[:,:expected_d]
    pad = np.zeros((t, expected_d - d), dtype=x.dtype)
    return np.concatenate([x, pad], axis=1)


def predict_video(video_path: str, topk=3) -> dict:
    global MODEL, IDX2LBL, IN_DIM
    if MODEL is None:
        MODEL, IDX2LBL, IN_DIM = safe_load_model(MODEL_PATH)
        app.logger.info("Model loaded | device=%s | IN_DIM=%d | classes=%d", DEVICE, IN_DIM, len(IDX2LBL))

    feats = extract_clip_features(video_path, target_fps=FPS, use_z=False)
    feats = pad_or_trim_sequence(feats, SEQ_LEN)
    feats = adapt_feature_dim(feats, IN_DIM)
    x = torch.from_numpy(feats).unsqueeze(0).to(DEVICE)  # (1,T,D)

    with torch.no_grad():
        logits = MODEL(x)  # (1, C)
        if torch.isnan(logits).any():
            return {"error": "model produced NaN logits (need more/cleaner training data)"}
        probs = torch.softmax(logits, dim=-1)[0].cpu().numpy()

    if not np.isfinite(probs).all():
        return {"error": "non-finite probabilities from model"}

    idxs = np.argsort(-probs)[:topk]
    items = [{"label": IDX2LBL[int(i)], "prob": float(probs[i])} for i in idxs]
    return {
        "topk": items,
        "top1": items[0]["label"],
        "t": int(feats.shape[0]),
        "d": int(feats.shape[1]),
        "debug": {"max_p": float(probs[idxs[0]]), "min_p": float(probs[idxs[-1]])}
    }


# ---------------------- routes ----------------------
INDEX_HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <title>ASL2Text — Local</title>
  <style>
    body { background:#0f172a; color:#e5e7eb; font-family: ui-sans-serif, system-ui, -apple-system; }
    .wrap { max-width: 960px; margin: 24px auto; }
    video { width: 100%; background: #000; border-radius: 10px; }
    button { background:#1f2937; color:#e5e7eb; border:1px solid #374151; padding:10px 14px; border-radius:10px; margin-right:8px; cursor:pointer; }
    button.primary { background:#2563eb; border-color:#1d4ed8; }
    #log { white-space: pre-wrap; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 13px; color:#93c5fd; }
    .row { margin-top: 14px; }
    .pill { display:inline-block; padding:6px 10px; background:#111827; border:1px solid #374151; border-radius:9999px; margin-right:6px;}
  </style>
</head>
<body>
  <div class="wrap">
    <h1>Record from webcam</h1>
    <video id="video" autoplay playsinline muted></video>
    <div class="row">
      <button id="start">Start Camera</button>
      <button id="rec" class="primary">● Record</button>
      <button id="stop">■ Stop</button>
      <button id="send">Send to Predict</button>
    </div>
    <div class="row"><div id="status"></div></div>
    <div class="row"><div id="pred"></div></div>
    <div class="row"><div id="log"></div></div>
  </div>
<script>
let mediaStream=null, mediaRecorder=null, chunks=[];
const $=(id)=>document.getElementById(id);
$("start").onclick = async ()=>{
  try {
    mediaStream = await navigator.mediaDevices.getUserMedia({video:true, audio:true});
    $("video").srcObject = mediaStream;
    $("status").textContent = "Camera ready";
  } catch(e){ alert("Could not access camera: "+e); }
};
$("rec").onclick = ()=>{
  if(!mediaStream){ alert("Start camera first"); return; }
  chunks=[];
  mediaRecorder = new MediaRecorder(mediaStream, {mimeType:'video/webm;codecs=vp9'});
  mediaRecorder.ondataavailable = (e)=>{ if(e.data.size>0) chunks.push(e.data); };
  mediaRecorder.onstop = ()=>{ $("status").textContent="Recording stopped"; };
  mediaRecorder.start();
  $("status").textContent = "Recording…";
};
$("stop").onclick = ()=>{
  if(mediaRecorder && mediaRecorder.state!=="inactive") mediaRecorder.stop();
};
$("send").onclick = async ()=>{
  if(chunks.length===0){ alert("Record something first"); return; }
  const blob = new Blob(chunks, {type:'video/webm'});
  const fd = new FormData(); fd.append('file', blob, 'clip.webm');
  $("status").textContent="Uploading…";
  try{
    const res = await fetch('/predict', {method:'POST', body: fd});
    const text = await res.text();                // robust: read as text then try JSON
    let js = {};
    try { js = JSON.parse(text); } catch(e) { js = {error: "Non-JSON response", raw:text}; }
    $("log").textContent = JSON.stringify(js, null, 2) + "\\n" + $("log").textContent;

    if(js.error){
      $("pred").textContent = "Error: " + js.error;
      $("status").textContent = "Error";
      return;
    }
    if(!js.top1 || !js.topk){
      $("pred").textContent = "No prediction returned.";
      $("status").textContent = "Done (no top1)";
      return;
    }
    $("pred").innerHTML =
      "<div>Top-1: <span class='pill'>" + js.top1 + "</span></div>" +
      "<div>Top-k: " + js.topk.map(it => "<span class='pill'>" + it.label + " (" + (it.prob*100).toFixed(1) + "%)</span>").join(" ") + "</div>" +
      "<div class='pill'>T=" + js.t + "</div>" +
      "<div class='pill'>D=" + js.d + "</div>";
    $("status").textContent = "Done";
  }catch(e){
    $("pred").textContent = "Request failed."; $("status").textContent = "Error";
  }
};
</script>
</body>
</html>
"""


@app.get("/health")
def health():
    return jsonify({"ok": True, "model": os.path.basename(MODEL_PATH)})


@app.route("/", methods=["GET"])
def index():
    return render_template_string(INDEX_HTML)


@app.route("/predict", methods=["POST"])
def route_predict():
    try:
        if "file" not in request.files:
            return jsonify({"error": "no file"}), 400
        f = request.files["file"]
        tmp = ROOT / "tmp"; tmp.mkdir(exist_ok=True)
        up_path = tmp / f"upload_{int(time.time()*1000)}.webm"
        f.save(str(up_path))

        # transcode to MP4 for OpenCV compatibility (best-effort)
        mp4_path = up_path.with_suffix(".mp4")
        try:
            subprocess.run([
                "ffmpeg", "-y", "-loglevel", "error", "-i", str(up_path),
                "-vf", "fps=25,scale=640:-2",
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-preset", "veryfast",
                "-c:a", "aac", "-b:a", "128k", str(mp4_path)
            ], check=True)
            src = str(mp4_path)
        except Exception:
            app.logger.warning("ffmpeg not available; using webm directly")
            src = str(up_path)

        pred = predict_video(src, topk=3)
        if "error" in pred:
            app.logger.error("Prediction error: %s", pred["error"])
        else:
            app.logger.info("Prediction OK: %s | T=%s D=%s | top1_p=%.3f",
                            pred.get("top1"), pred.get("t"), pred.get("d"),
                            pred.get("debug", {}).get("max_p", -1.0))
        try:
            up_path.unlink(missing_ok=True)
        except Exception:
            pass
        return jsonify(pred), 200
    except Exception as e:
        app.logger.error("Predict failed: %s\n%s", e, traceback.format_exc())
        return jsonify({"error": str(e)}), 500


# Flask 3.x: emulate before_first_request with a one-time flag
@app.before_request
def _lazy_load_once():
    global MODEL, IDX2LBL, IN_DIM
    if getattr(app, "_model_loaded", False):
        return
    MODEL, IDX2LBL, IN_DIM = safe_load_model(MODEL_PATH)
    app._model_loaded = True
    app.logger.info("Model loaded once | device=%s | IN_DIM=%d | classes=%d",
                    DEVICE, IN_DIM, len(IDX2LBL))


if __name__ == "__main__":
    # To fail fast at startup instead of lazy-load, uncomment:
    # MODEL, IDX2LBL, IN_DIM = safe_load_model(MODEL_PATH)
    app.run(host="127.0.0.1", port=8000, debug=False, use_reloader=False, threaded=True)
