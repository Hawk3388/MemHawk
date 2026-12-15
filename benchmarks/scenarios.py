"""Scenario format, validation and loading.

A scenario replays real chat sessions through an engine and asks probes
between sessions::

    {
      "id": "...", "suite": "generated" | "handwritten", "split": "dev" | "holdout",
      "sessions": [
        {"day": 0, "turns": [{"user": "...", "assistant": "...", "memory_keys": ["slot"]}]}
      ],
      "checkpoints": [
        {"after_session": 1, "probes": [
          {"id": "...", "kind": "updated", "query": "...", "history": [...],
           "expect": ["PostgreSQL 16"], "forbid": ["MySQL 8"]}
        ]}
      ]
    }

``expect`` lists evidence strings that must each appear in at least one
retrieved memory. An empty ``expect`` marks a negative probe: nothing should be
retrieved. ``forbid`` lists stale or conflicting evidence that must not be
injected without the correct evidence next to it. ``memory_keys`` is optional
oracle information that is only handed to engines explicitly marked as oracle
variants.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from .generator import SPLITS

DATA_DIR = Path(__file__).with_name("data")
HANDWRITTEN_FILES = {
    "dev": DATA_DIR / "handwritten_dev.json",
    "holdout": DATA_DIR / "handwritten_holdout.json",
}


def normalize(text: str) -> str:
    return " ".join(text.split()).casefold()


def validate_scenario(scenario: dict[str, Any]) -> None:
    """Raise ``ValueError`` if the scenario's ground truth is not trustworthy."""
    sid = scenario.get("id", "<missing id>")
    if scenario.get("split") not in SPLITS:
        raise ValueError(f"{sid}: split must be one of {SPLITS}")
    sessions = scenario.get("sessions") or []
    if not sessions:
        raise ValueError(f"{sid}: needs at least one session")
    for session in sessions:
        for turn in session.get("turns", []):
            if not turn.get("user", "").strip() or not turn.get("assistant", "").strip():
                raise ValueError(f"{sid}: every turn needs user and assistant text")

    probe_ids = set()
    for checkpoint in scenario.get("checkpoints", []):
        after = checkpoint["after_session"]
        if not 0 <= after < len(sessions):
            raise ValueError(f"{sid}: checkpoint after unknown session {after}")
        seen_text = normalize(
            " ".join(
                f"{turn['user']} {turn['assistant']}"
                for session in sessions[: after + 1]
                for turn in session["turns"]
            )
        )
        for probe in checkpoint.get("probes", []):
            pid = probe.get("id")
            if not pid or pid in probe_ids:
                raise ValueError(f"{sid}: probe IDs must be unique and non-empty")
            probe_ids.add(pid)
            if not probe.get("query", "").strip() or not probe.get("kind"):
                raise ValueError(f"{sid}/{pid}: needs query and kind")
            visible = normalize(
                probe["query"]
                + " "
                + " ".join(m.get("content", "") for m in probe.get("history", []))
            )
            for marker in probe.get("expect", []):
                if normalize(marker) not in seen_text:
                    raise ValueError(
                        f"{sid}/{pid}: expected evidence {marker!r} was never stated "
                        "before the checkpoint"
                    )
                if normalize(marker) in visible:
                    raise ValueError(
                        f"{sid}/{pid}: expected evidence {marker!r} leaks into the "
                        "query or probe history"
                    )
            for marker in probe.get("forbid", []):
                if normalize(marker) not in seen_text:
                    raise ValueError(
                        f"{sid}/{pid}: forbidden evidence {marker!r} was never stated"
                    )
            overlap = {normalize(m) for m in probe.get("expect", [])} & {
                normalize(m) for m in probe.get("forbid", [])
            }
            if overlap:
                raise ValueError(f"{sid}/{pid}: evidence both expected and forbidden")


def load_handwritten(splits: tuple[str, ...] = SPLITS) -> list[dict[str, Any]]:
    scenarios = []
    for split in splits:
        path = HANDWRITTEN_FILES[split]
        data = json.loads(path.read_text(encoding="utf-8"))
        for scenario in data["scenarios"]:
            scenario.setdefault("suite", "handwritten")
            scenario.setdefault("split", split)
            if scenario["split"] != split:
                raise ValueError(f"{scenario['id']}: stored in the wrong split file")
            validate_scenario(scenario)
            scenarios.append(scenario)
    return scenarios


def load_scenario_file(path: Path) -> list[dict[str, Any]]:
    """Load extra project-specific scenarios in the same format."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    scenarios = data["scenarios"] if isinstance(data, dict) else data
    for scenario in scenarios:
        scenario.setdefault("suite", "custom")
        validate_scenario(scenario)
    return scenarios
