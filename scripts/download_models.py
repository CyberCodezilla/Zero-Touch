"""CLI wrapper around handsfree.models.download_models."""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

# Allow direct execution from repo root without installing package first
_SRC = Path(__file__).resolve().parent.parent / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from handsfree.models import download_models  # noqa: E402


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Download offline models for Hands-Free Desktop.")
    parser.add_argument("--with-hand", action="store_true", help="Also download HandLandmarker model")
    parser.add_argument("--with-en-in", action="store_true", help="Also download Vosk Indian English model")
    parser.add_argument("--skip-vosk-us", action="store_true", help="Skip Vosk US English model")
    parser.add_argument("--all", action="store_true", help="Download all supported models")
    args = parser.parse_args(argv)

    download_models(
        include_hand=args.with_hand or args.all,
        include_en_in=args.with_en_in or args.all,
        include_vosk_us=not args.skip_vosk_us,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
