# Find My Photos — selfie-based face search

Scans every photo in a public (link-shared) Google Drive folder, then lets
anyone upload a selfie and see just the photos they're in.

Built for: https://drive.google.com/drive/folders/1XxUgn2IBPlDZR_C8jhcJTwbr5Q9Nrj_k
("Supriya+Arnav", shared "Anyone with the link can view" — confirmed, so
no OAuth login is needed, just a free API key).

## How it works

1. `download_photos.py` — walks the folder (and every subfolder, e.g.
   Wedding, Mehandi, Haldi) and downloads every image to `photos/`,
   recording each file's Drive id in `manifest.json`.
2. `build_index.py` — runs face detection on every downloaded photo and
   saves each detected face's embedding (a 128-number fingerprint) plus
   the photo's Drive link into `index.pkl`. This is the slow, one-time
   step — expect roughly 0.5–2 seconds per photo on a normal laptop CPU,
   so ~2–6 hours for 10–12k photos. Both scripts are resumable: stop
   anytime (Ctrl+C) and re-run the same command to continue where you
   left off.
3. `app.py` — a small web app. Upload a selfie, it computes that face's
   embedding and compares it against every embedding in `index.pkl`,
   returning photos whose closest face is within a distance threshold
   (default 0.55 — lower = stricter). Results link straight back to the
   original Drive files, so the deployed app never has to host 40+ GB of
   photos itself — only the ~tens-of-MB `index.pkl`.

## 1. Get a free Google API key

1. https://console.cloud.google.com/ → create a project (no billing needed)
2. "APIs & Services" → "Library" → enable **Google Drive API**
3. "APIs & Services" → "Credentials" → "Create Credentials" → **API key**
4. (Optional but recommended) restrict the key to the Drive API only

```bash
export GOOGLE_API_KEY="paste-your-key-here"
```

## 2. Install dependencies

`face_recognition` depends on `dlib`, which compiles from source unless you
use the provided Docker image. Locally:

```bash
# Debian/Ubuntu build deps for dlib:
sudo apt-get install -y build-essential cmake libopenblas-dev liblapack-dev
pip install -r requirements.txt
```

(On Windows, it's much easier to just use Docker — see below.)

## 3. Download the photos

```bash
python download_photos.py --folder-id 1XxUgn2IBPlDZR_C8jhcJTwbr5Q9Nrj_k --out photos/
```

This can take a while for 10–12k photos depending on your connection —
let it run, it's safe to stop and resume.

## 4. Build the face index

```bash
python build_index.py --manifest manifest.json --index index.pkl
```

This is the slowest step. You can leave it running overnight. Use
`--model cnn` instead of the default `--model hog` only if you have a GPU
and want higher accuracy on hard-to-detect faces (much slower on CPU).

## 5. Run it

```bash
python app.py
# open http://localhost:8000
```

Upload a clear, front-facing selfie and it'll show every matching photo.

## 6. Deploy it (so others can use it too)

Once `index.pkl` exists, build and ship the Docker image — it bundles the
index but not the raw photos (results link back to Drive):

```bash
docker build -t find-my-photos .
docker run -p 8000:8000 find-my-photos
```

Free hosting options that work well for this:
- **Hugging Face Spaces** (Docker SDK) — easiest, fully free, no card.
- **Google Cloud Run** — generous free tier, scales to zero when idle.
- **Render / Railway** — simple Docker deploys, free/cheap tier.

Push the image (or the repo, if the platform builds from source) and set
the start command to `python app.py` (already the Dockerfile's `CMD`).

## Notes & tuning

- `MATCH_THRESHOLD` env var controls strictness (default `0.55`). If you
  get too many false positives, lower it (e.g. `0.5`); if real matches are
  missed, raise it slightly (e.g. `0.6`).
- Group photos only index faces that are reasonably sized/visible — very
  small or heavily angled faces in big group shots may be missed. Rerun
  `build_index.py --upsample 2` to catch smaller faces (slower).
- This reads a folder shared as "Anyone with the link" — nothing here
  requires owning the folder or signing in as its owner.
