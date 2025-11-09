// --- upload flow with top-k + feedback ---
let lastClipId = null;
uploadForm.addEventListener("submit", async (e) => {
  e.preventDefault();
  uploadRes.textContent = "Predicting...";
  const fd = new FormData();
  fd.append("file", videoFile.files[0]);
  const r = await fetch("/predict", { method: "POST", body: fd });
  const j = await r.json();

  const predBox = document.getElementById("predBox");
  const table = document.getElementById("predTable");
  if (j.ok) {
    lastClipId = j.clip_id || null;
    const rows = j.topk.map((p, i) => `<tr><td>#${i+1}</td><td>${p.label}</td><td>${(p.score*100).toFixed(1)}%</td></tr>`).join("");
    table.innerHTML = `<tr><th>Rank</th><th>Label</th><th>Confidence</th></tr>${rows}`;
    predBox.style.display = "block";
    uploadRes.textContent = `Top-1: ${j.top1.label} (${(j.top1.score*100).toFixed(1)}%)`;
  } else {
    predBox.style.display = "none";
    uploadRes.textContent = `Error: ${j.error || "Failed"}`;
  }
});

document.getElementById("sendFeedback").onclick = async () => {
  const correct = document.getElementById("correctLabel").value.trim();
  if (!correct) return;
  const predicted = document.querySelector("#predTable tr:nth-child(2) td:nth-child(2)")?.textContent || "";
  const fd = new FormData();
  fd.append("predicted", predicted);
  fd.append("correct", correct);
  fd.append("clip_id", lastClipId || "");
  const r = await fetch("/feedback", { method: "POST", body: fd });
  const j = await r.json();
  uploadRes.textContent = j.ok ? "Thanks! Feedback saved." : `Feedback error: ${j.error || "Failed"}`;
};

// --- recording: prefer MP4/H.264, fallback to WebM ---
recBtn.onclick = () => {
  chunks = [];
  let mime = "";
  if (MediaRecorder.isTypeSupported("video/mp4;codecs=avc1")) mime = "video/mp4;codecs=avc1";
  else if (MediaRecorder.isTypeSupported("video/webm;codecs=vp9")) mime = "video/webm;codecs=vp9";
  else if (MediaRecorder.isTypeSupported("video/webm;codecs=vp8")) mime = "video/webm;codecs=vp8";

  try { mediaRecorder = new MediaRecorder(mediaStream, mime ? { mimeType: mime } : undefined); }
  catch (e) { liveRes.textContent = "Recorder not supported in this browser."; return; }

  mediaRecorder.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
  mediaRecorder.onstop = () => { sendBtn.disabled = false; };
  mediaRecorder.start();
  liveRes.textContent = `Recording… (${mime || "auto"})`;
  recBtn.disabled = true; stopBtn.disabled = false; sendBtn.disabled = true;
};

sendBtn.onclick = async () => {
  liveRes.textContent = "Predicting…";
  const blob = new Blob(chunks, { type: mediaRecorder.mimeType || "video/webm" });
  const ext = (mediaRecorder.mimeType || "").includes("mp4") ? "mp4" : "webm";
  const fd = new FormData();
  fd.append("file", new File([blob], `webcam.${ext}`, { type: mediaRecorder.mimeType || `video/${ext}` }));
  const r = await fetch("/predict", { method: "POST", body: fd });
  const j = await r.json();
  if (j.ok) {
    lastClipId = j.clip_id || null;
    const rows = j.topk.map((p, i) => `<tr><td>#${i+1}</td><td>${p.label}</td><td>${(p.score*100).toFixed(1)}%</td></tr>`).join("");
    document.getElementById("predTable").innerHTML = `<tr><th>Rank</th><th>Label</th><th>Confidence</th></tr>${rows}`;
    document.getElementById("predBox").style.display = "block";
    liveRes.textContent = `Top-1: ${j.top1.label} (${(j.top1.score*100).toFixed(1)}%)`;
  } else {
    liveRes.textContent = `Error: ${j.error || "Failed"}`;
  }
  sendBtn.disabled = true;
};
