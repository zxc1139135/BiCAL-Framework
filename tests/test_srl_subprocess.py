from __future__ import annotations

import sys
from pathlib import Path

from bical.srl import SubprocessSRL


def test_subprocess_srl_roundtrip(tmp_path: Path):
    worker = tmp_path / "worker.py"
    worker.write_text(
        """
import json
import sys
for line in sys.stdin:
    text = json.loads(line)["text"]
    payload = {"frames": [{"predicate": "uses", "predicate_index": 2, "negated": False,
        "arguments": [{"text": text[:1], "role": "ARG0", "entity_type": "ENTITY", "start": 0, "end": 1}]}]}
    print(json.dumps(payload), flush=True)
""".strip()
        + "\n",
        encoding="utf-8",
    )
    with SubprocessSRL([sys.executable, "-u", str(worker)]) as backend:
        frames = backend.frames("A uses B")
    assert frames[0].predicate == "uses"
    assert frames[0].arguments[0].text == "A"
