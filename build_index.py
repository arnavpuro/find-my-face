"""
Scans every downloaded photo, detects faces, and stores their embeddings
in a single index file (index.pkl) alongside the Drive file id so the
app can link back to the original photo without re-hosting images.

Usage:
    python build_index.py --manifest manifest.json --index index.pkl

Resumable: already-indexed file ids are skipped on re-run.
Uses the HOG detector (CPU, fast) by default; pass --model cnn for the
more accurate (but much slower, GPU-recommended) model.
"""
import argparse
import json
import pickle
from pathlib import Path

import face_recognition
from tqdm import tqdm


def load_index(path: Path):
    if path.exists():
        with open(path, "rb") as fh:
            return pickle.load(fh)
    return {}


def save_index(path: Path, index):
    with open(path, "wb") as fh:
        pickle.dump(index, fh)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--manifest", default="manifest.json")
    ap.add_argument("--index", default="index.pkl")
    ap.add_argument("--model", default="hog", choices=["hog", "cnn"])
    ap.add_argument("--upsample", type=int, default=1,
                     help="Upsample factor for face detection; raise to 2 to catch small/far faces")
    args = ap.parse_args()

    manifest = json.loads(Path(args.manifest).read_text())
    index_path = Path(args.index)
    index = load_index(index_path)  # file_id -> list of {encoding, view_url, thumbnail_url, name}

    todo = [(fid, meta) for fid, meta in manifest.items() if fid not in index]
    print(f"{len(todo)} photos to index ({len(index)} already done).")

    processed = 0
    for file_id, meta in tqdm(todo, desc="Indexing faces"):
        local_path = meta["local_path"]
        if not Path(local_path).exists():
            continue
        try:
            image = face_recognition.load_image_file(local_path)
            locations = face_recognition.face_locations(
                image, number_of_times_to_upsample=args.upsample, model=args.model
            )
            encodings = face_recognition.face_encodings(image, known_face_locations=locations)
        except Exception as e:
            print(f"  error on {local_path}: {e}")
            encodings = []

        index[file_id] = {
            "encodings": [enc.tolist() for enc in encodings],
            "name": meta["name"],
            "rel_path": meta["rel_path"],
            "view_url": meta["view_url"],
            "thumbnail_url": meta["thumbnail_url"],
        }
        processed += 1
        if processed % 100 == 0:
            save_index(index_path, index)

    save_index(index_path, index)
    total_faces = sum(len(v["encodings"]) for v in index.values())
    print(f"Done. Indexed {processed} new photos this run. "
          f"Index now covers {len(index)} photos / {total_faces} detected faces.")


if __name__ == "__main__":
    main()
