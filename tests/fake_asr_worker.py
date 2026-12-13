"""Stand-in for balivoice/asr_worker.py: same CLI and stdout protocol, no model."""
import json
import os
import sys

job = json.load(open(sys.argv[1], encoding="utf-8"))
files = job["files"]
texts = []
for i, f in enumerate(files, 1):
    if "bad" in os.path.basename(f):
        print("ERROR model gagal memuat", flush=True)
        sys.exit(1)
    texts.append(f"teks {os.path.basename(f)} {job['lang']}")
    print(f"PROGRESS {i} {len(files)}", flush=True)
json.dump({"texts": texts}, open(sys.argv[2], "w", encoding="utf-8"))
