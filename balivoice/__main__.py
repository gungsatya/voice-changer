"""Run the app: python -m balivoice [--share] [--port 7860] [--password …]"""

import argparse
import os

from .ui import launch


def main() -> None:
    ap = argparse.ArgumentParser(description="BaliVoice")
    ap.add_argument("--share", action="store_true", help="buat link publik sementara (gradio.live)")
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--password", default=os.environ.get("BALIVOICE_PASSWORD") or None,
                    help="minta login (pengguna: bali) sebelum membuka aplikasi; default dari BALIVOICE_PASSWORD")
    args = ap.parse_args()
    launch(share=args.share, port=args.port, password=args.password)


if __name__ == "__main__":
    main()
