"""
Upload-a-selfie face search app.

Loads the pre-built index.pkl (file_id -> face encodings + Drive links)
and lets a visitor upload a selfie; returns every indexed photo whose
closest face encoding is within the match threshold.

Run locally:
    python app.py
Then open http://localhost:8000
"""
import io
import os
import pickle
from pathlib import Path

import face_recognition
import numpy as np
from fastapi import FastAPI, File, UploadFile, Form
from fastapi.responses import HTMLResponse, JSONResponse

INDEX_PATH = os.environ.get("INDEX_PATH", "index.pkl")
# Optional: URL to download index.pkl from at startup when it isn't on disk
# (keeps face data out of the public repo/image).
INDEX_URL = os.environ.get("INDEX_URL")
MATCH_THRESHOLD_DEFAULT = float(os.environ.get("MATCH_THRESHOLD", "0.55"))

app = FastAPI(title="Find My Photos")

_flat_encodings = None  # np.ndarray [N, 128]
_flat_meta = None       # list of dicts, one per encoding


def load_index():
    global _flat_encodings, _flat_meta
    if not os.path.exists(INDEX_PATH) and INDEX_URL:
        import urllib.request
        print(f"Downloading index from INDEX_URL to {INDEX_PATH} ...")
        urllib.request.urlretrieve(INDEX_URL, INDEX_PATH)
    if not os.path.exists(INDEX_PATH):
        print(f"WARNING: {INDEX_PATH} not found and INDEX_URL not set; starting with an empty index.")
        _flat_encodings = np.zeros((0, 128))
        _flat_meta = []
        return
    with open(INDEX_PATH, "rb") as fh:
        index = pickle.load(fh)

    encodings = []
    meta = []
    for file_id, entry in index.items():
        for enc in entry["encodings"]:
            encodings.append(enc)
            meta.append({
                "file_id": file_id,
                "name": entry["name"],
                "rel_path": entry["rel_path"],
                "view_url": entry["view_url"],
                "thumbnail_url": entry["thumbnail_url"],
            })
    _flat_encodings = np.array(encodings) if encodings else np.zeros((0, 128))
    _flat_meta = meta
    print(f"Loaded {len(index)} photos, {len(meta)} face encodings.")


@app.on_event("startup")
def _startup():
    load_index()


INDEX_HTML = """
<!doctype html>
<html>
<head>
  <meta charset="utf-8">
  <title>Find My Photos</title>
  <meta name="viewport" content="width=device-width, initial-scale=1">
  <style>
    body { font-family: system-ui, sans-serif; max-width: 900px; margin: 40px auto; padding: 0 16px; }
    h1 { font-size: 1.4rem; }
    #drop { border: 2px dashed #999; border-radius: 12px; padding: 32px; text-align: center; color: #555; cursor: pointer; }
    #drop.drag { background: #f0f6ff; border-color: #4a90e2; }
    #preview { max-width: 220px; margin: 16px auto; display: none; border-radius: 8px; }
    #status { margin: 16px 0; color: #444; }
    #results { display: grid; grid-template-columns: repeat(auto-fill, minmax(180px, 1fr)); gap: 12px; margin-top: 20px; }
    #results a { display: block; }
    #results img { width: 100%; border-radius: 8px; display: block; }
    button { background: #4a90e2; color: white; border: none; padding: 10px 18px; border-radius: 8px; font-size: 1rem; cursor: pointer; margin-top: 12px; }
    button:disabled { background: #aaa; }
  </style>
</head>
<body>
  <h1>Find My Photos</h1>
  <p>Upload a clear selfie and we'll show every photo you appear in.</p>
  <div id="drop">Click to choose a selfie, or drag one here
    <input id="file" type="file" accept="image/*" style="display:none">
  </div>
  <img id="preview">
  <div style="text-align:center">
    <button id="go" disabled>Search</button>
  </div>
  <div id="status"></div>
  <div id="results"></div>

<script>
const drop = document.getElementById('drop');
const fileInput = document.getElementById('file');
const preview = document.getElementById('preview');
const go = document.getElementById('go');
const status = document.getElementById('status');
const results = document.getElementById('results');
let selectedFile = null;

drop.onclick = () => fileInput.click();
['dragover','dragleave','drop'].forEach(ev => drop.addEventListener(ev, e => {
  e.preventDefault();
  drop.classList.toggle('drag', ev === 'dragover');
}));
drop.addEventListener('drop', e => handleFile(e.dataTransfer.files[0]));
fileInput.addEventListener('change', e => handleFile(e.target.files[0]));

function handleFile(f) {
  if (!f) return;
  selectedFile = f;
  preview.src = URL.createObjectURL(f);
  preview.style.display = 'block';
  go.disabled = false;
}

go.onclick = async () => {
  if (!selectedFile) return;
  go.disabled = true;
  status.textContent = 'Searching... this can take a little while for large albums.';
  results.innerHTML = '';
  const form = new FormData();
  form.append('selfie', selectedFile);
  try {
    const res = await fetch('/search', { method: 'POST', body: form });
    const data = await res.json();
    if (data.error) {
      status.textContent = data.error;
    } else {
      status.textContent = `Found ${data.matches.length} photo(s).`;
      for (const m of data.matches) {
        const a = document.createElement('a');
        a.href = m.view_url; a.target = '_blank';
        const img = document.createElement('img');
        img.src = m.thumbnail_url; img.loading = 'lazy';
        a.appendChild(img);
        results.appendChild(a);
      }
    }
  } catch (e) {
    status.textContent = 'Something went wrong: ' + e;
  }
  go.disabled = false;
};
</script>
</body>
</html>
"""


@app.get("/", response_class=HTMLResponse)
def index_page():
    return INDEX_HTML


@app.post("/search")
async def search(selfie: UploadFile = File(...), threshold: float = Form(MATCH_THRESHOLD_DEFAULT)):
    if _flat_encodings.shape[0] == 0:
        return JSONResponse({"error": "Index is empty. Run build_index.py first."})

    raw = await selfie.read()
    try:
        image = face_recognition.load_image_file(io.BytesIO(raw))
        query_encodings = face_recognition.face_encodings(image)
    except Exception as e:
        return JSONResponse({"error": f"Could not read that image: {e}"})

    if not query_encodings:
        return JSONResponse({"error": "No face detected in the uploaded selfie. Try a clearer, front-facing photo."})

    query = query_encodings[0]  # use the largest/first detected face
    distances = np.linalg.norm(_flat_encodings - query, axis=1)

    # keep the single best (smallest-distance) match per source photo
    best_per_photo = {}
    for dist, meta in zip(distances, _flat_meta):
        if dist > threshold:
            continue
        key = meta["file_id"]
        if key not in best_per_photo or dist < best_per_photo[key][0]:
            best_per_photo[key] = (dist, meta)

    matches = sorted(best_per_photo.values(), key=lambda t: t[0])
    return JSONResponse({
        "matches": [
            {"view_url": m["view_url"], "thumbnail_url": m["thumbnail_url"], "distance": round(float(d), 3)}
            for d, m in matches
        ]
    })


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=int(os.environ.get("PORT", 8000)))
