"""Download both repositories exactly as committed (by revision), the way the mirror would.
Usage: HF_UP_TOKEN=... python fetch_committed.py ARTIFACT_REPO ARTIFACT_REVISION MODEL_REPO MODEL_REVISION OUT_DIR"""
import os, sys
from huggingface_hub import snapshot_download
art, art_rev, slm, slm_rev, out = sys.argv[1:6]
t = os.environ.get("HF_UP_TOKEN") or False
a = snapshot_download(art, revision=art_rev, token=t, local_dir=os.path.join(out, "dl_art"))
m = snapshot_download(slm, revision=slm_rev, token=t, local_dir=os.path.join(out, "dl_slm"))
print("downloaded", a, m)
