"""Tamper-evident hash-chained append-only JSONL trial ledger."""

from __future__ import annotations

import hashlib
import json
import os
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

GENESIS_HASH = "0" * 64


class LedgerTamperError(RuntimeError):
    """Raised when the hash-chained ledger fails integrity verification."""


def _canonical_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


class TrialLedger:
    """Append-only JSONL ledger where every record hashes its predecessor."""

    def __init__(self, path: Path | str):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._seq = 0
        self._last_hash = GENESIS_HASH
        if self.path.exists() and self.path.stat().st_size > 0:
            self.verify_chain()

    @property
    def last_hash(self) -> str:
        return self._last_hash

    @property
    def seq(self) -> int:
        return self._seq

    def append(self, event_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        record_body = {
            "seq": self._seq,
            "ts": datetime.now(UTC).isoformat(),
            "event_type": event_type,
            "payload": payload,
            "prev_hash": self._last_hash,
        }
        entry_hash = hashlib.sha256(_canonical_json(record_body).encode("utf-8")).hexdigest()
        record = {**record_body, "entry_hash": entry_hash}
        line = _canonical_json(record) + "\n"

        with self.path.open("a", encoding="utf-8") as f:
            f.write(line)
            f.flush()
            os.fsync(f.fileno())

        self._seq += 1
        self._last_hash = entry_hash
        return record

    def read_all(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        entries: list[dict[str, Any]] = []
        with self.path.open("r", encoding="utf-8") as f:
            for line in f:
                s = line.strip()
                if s:
                    entries.append(json.loads(s))
        return entries

    def verify_chain(self) -> bool:
        """Verify sequence ordering, prev_hash links, and SHA-256 entry hashes. Fails closed."""
        entries = self.read_all()
        prev = GENESIS_HASH
        for expected_seq, rec in enumerate(entries):
            if rec.get("seq") != expected_seq:
                raise LedgerTamperError(
                    f"Sequence mismatch at index {expected_seq}: got {rec.get('seq')}"
                )
            if rec.get("prev_hash") != prev:
                raise LedgerTamperError(
                    f"prev_hash mismatch at seq={expected_seq}: expected {prev}, got {rec.get('prev_hash')}"
                )
            entry_hash = rec.get("entry_hash")
            body = {k: v for k, v in rec.items() if k != "entry_hash"}
            computed = hashlib.sha256(_canonical_json(body).encode("utf-8")).hexdigest()
            if entry_hash != computed:
                raise LedgerTamperError(
                    f"entry_hash mismatch at seq={expected_seq}: expected {computed}, got {entry_hash}"
                )
            prev = entry_hash

        self._seq = len(entries)
        self._last_hash = prev
        return True

    def count_scientific_trials(self) -> int:
        return sum(1 for r in self.read_all() if r.get("event_type") == "TRIAL")

    def count_event(self, event_type: str) -> int:
        return sum(1 for r in self.read_all() if r.get("event_type") == event_type)
