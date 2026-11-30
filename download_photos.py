"""
Recursively lists and downloads every image under a public (link-shared)
Google Drive folder, using only an API key (no OAuth needed) since the
folder's files are shared as "Anyone with the link".

Usage:
    export GOOGLE_API_KEY="your-api-key-here"
    python download_photos.py --folder-id 1XxUgn2IBPlDZR_C8jhcJTwbr5Q9Nrj_k --out photos/

Get a free API key:
    1. https://console.cloud.google.com/ -> create a project (free)
    2. APIs & Services -> Library -> enable "Google Drive API"
    3. APIs & Services -> Credentials -> Create Credentials -> API key
    (No billing account is required for this quota level.)

Resumable: already-downloaded files (matched by Drive file id recorded in
manifest.json) are skipped on re-run, so you can safely stop/restart.
"""
import argparse
import json
import os
import sys
import time
from pathlib import Path

import requests
from tqdm import tqdm

API_KEY = os.environ.get("GOOGLE_API_KEY")
DRIVE_API = "https://www.googleapis.com/drive/v3"
FOLDER_MIME = "application/vnd.google-apps.folder"


def list_children(folder_id, api_key, page_token=None):
    params = {
        "q": f"'{folder_id}' in parents and trashed = false",
        "fields": "nextPageToken, files(id, name, mimeType, size)",
        "pageSize": 1000,
        "key": api_key,
    }
    if page_token:
        params["pageToken"] = page_token
    r = requests.get(f"{DRIVE_API}/files", params=params, timeout=30)
    r.raise_for_status()
    return r.json()


def walk_folder(folder_id, api_key, rel_path=""):
    """Yields (file_id, name, size, rel_path) for every image file under folder_id."""
    page_token = None
    while True:
        data = list_children(folder_id, api_key, page_token)
        for f in data.get("files", []):
            if f["mimeType"] == FOLDER_MIME:
                yield from walk_folder(f["id"], api_key, os.path.join(rel_path, f["name"]))
            elif f["mimeType"].startswith("image/"):
                yield f["id"], f["name"], int(f.get("size", 0)), rel_path
        page_token = data.get("nextPageToken")
        if not page_token:
            break


def download_file(file_id, api_key, dest_path, retries=3):
    url = f"{DRIVE_API}/files/{file_id}"
    params = {"alt": "media", "key": api_key}
    for attempt in range(retries):
        try:
            r = requests.get(url, params=params, timeout=60, stream=True)
            if r.status_code == 200:
                with open(dest_path, "wb") as fh:
                    for chunk in r.iter_content(chunk_size=1 << 16):
                        fh.write(chunk)
                return True
            elif r.status_code in (403, 404):
                print(f"  skip {file_id}: HTTP {r.status_code} ({r.text[:120]})", file=sys.stderr)
                return False
        except requests.RequestException as e:
            print(f"  retry {file_id}: {e}", file=sys.stderr)
        time.sleep(2 * (attempt + 1))
    return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--folder-id", required=True, help="Root Drive folder ID")
    ap.add_argument("--out", default="photos", help="Output directory")
    ap.add_argument("--manifest", default="manifest.json", help="Manifest file path")
    args = ap.parse_args()

    api_key = API_KEY
    if not api_key:
        sys.exit("Set GOOGLE_API_KEY environment variable first.")

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    manifest_path = Path(args.manifest)
    manifest = {}
    if manifest_path.exists():
        manifest = json.loads(manifest_path.read_text())

    print("Listing all images under the folder (this may take a minute)...")
    entries = list(walk_folder(args.folder_id, api_key))
    print(f"Found {len(entries)} image files.")

    new_count = 0
    for file_id, name, size, rel_path in tqdm(entries, desc="Downloading"):
        if file_id in manifest and Path(manifest[file_id]["local_path"]).exists():
            continue  # already downloaded
        sub_dir = out_dir / rel_path
        sub_dir.mkdir(parents=True, exist_ok=True)
        # prefix with file_id to avoid name collisions across subfolders
        local_name = f"{file_id}__{name}"
        local_path = sub_dir / local_name
        ok = download_file(file_id, api_key, local_path)
        if ok:
            manifest[file_id] = {
                "name": name,
                "rel_path": rel_path,
                "local_path": str(local_path),
                "size": size,
                "view_url": f"https://drive.google.com/file/d/{file_id}/view",
                "thumbnail_url": f"https://drive.google.com/thumbnail?id={file_id}&sz=w800",
            }
            new_count += 1
            if new_count % 50 == 0:
                manifest_path.write_text(json.dumps(manifest, indent=0))

    manifest_path.write_text(json.dumps(manifest, indent=0))
    print(f"Done. Downloaded {new_count} new files. Manifest: {manifest_path} ({len(manifest)} total entries).")


if __name__ == "__main__":
    main()
