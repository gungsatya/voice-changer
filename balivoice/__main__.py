"""Run the app: python -m balivoice [--share] [--port 7860]"""

import argparse

from .ui import launch


def main() -> None:
    ap = argparse.ArgumentParser(description="BaliVoice")
    ap.add_argument("--share", action="store_true", help="buat link publik sementara (gradio.live)")
    ap.add_argument("--port", type=int, default=7860)
    args = ap.parse_args()
    launch(share=args.share, port=args.port)


if __name__ == "__main__":
    main()
