#!/usr/bin/env python3
from __future__ import annotations

import argparse
import contextlib
import json
import sys

from bical.srl import AllenNLPSRL, frame_to_mapping


def main() -> None:
    parser = argparse.ArgumentParser(description="JSON-lines SRL worker")
    parser.add_argument("--archive", required=True)
    args = parser.parse_args()
    with contextlib.redirect_stdout(sys.stderr):
        backend = AllenNLPSRL(args.archive)
    for line in sys.stdin:
        if not line.strip():
            continue
        try:
            text = str(json.loads(line)["text"])
            with contextlib.redirect_stdout(sys.stderr):
                frames = backend.frames(text)
            payload = {"frames": [frame_to_mapping(frame) for frame in frames]}
        except Exception as exc:
            payload = {"error": f"{type(exc).__name__}: {exc}"}
        sys.stdout.write(json.dumps(payload, ensure_ascii=False) + "\n")
        sys.stdout.flush()


if __name__ == "__main__":
    main()
