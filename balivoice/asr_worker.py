"""Runs inside the separate ASR virtualenv (/content/asr-env).

Usage: python asr_worker.py job.json out.json
job.json: {"files": [...], "lang": "ban_Latn", "model_card": "omniASR_LLM_1B_v2", "batch_size": 4}
stdout:   "PROGRESS <done> <total>" lines, or "ERROR <message>" then exit code 1.
out.json: {"texts": [...]} aligned with files.
"""

import json
import sys


def main(job_path: str, out_path: str) -> int:
    try:
        with open(job_path, encoding="utf-8") as f:
            job = json.load(f)
        files, lang = job["files"], job.get("lang", "ban_Latn")
        bs = int(job.get("batch_size", 4))
        from omnilingual_asr.models.inference.pipeline import ASRInferencePipeline

        pipe = ASRInferencePipeline(model_card=job.get("model_card", "omniASR_LLM_1B_v2"))
        texts: list[str] = []
        print(f"PROGRESS 0 {len(files)}", flush=True)
        for i in range(0, len(files), bs):
            chunk = files[i : i + bs]
            texts.extend(pipe.transcribe(chunk, lang=[lang] * len(chunk), batch_size=bs))
            print(f"PROGRESS {len(texts)} {len(files)}", flush=True)
        with open(out_path, "w", encoding="utf-8") as f:
            json.dump({"texts": texts}, f, ensure_ascii=False)
        return 0
    except Exception as e:  # report any failure to the parent in one line
        msg = " ".join(f"{type(e).__name__}: {e}".split())
        print(f"ERROR {msg}", flush=True)
        return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1], sys.argv[2]))
