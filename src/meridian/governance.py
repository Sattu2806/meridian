"""Tamper-evident (hash-chained) audit log."""

from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import UTC, datetime

GENESIS = "0" * 64


def now() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def _canon(obj) -> str:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), default=str)


def audit(conn: sqlite3.Connection, actor: str, action: str, target: str, detail: dict) -> str:
    row = conn.execute("SELECT hash FROM audit_log ORDER BY seq DESC LIMIT 1").fetchone()
    prev = row[0] if row else GENESIS
    ts = now()
    body = _canon({"ts": ts, "actor": actor, "action": action, "target": target, "detail": detail})
    h = hashlib.sha256((prev + body).encode()).hexdigest()
    conn.execute(
        "INSERT INTO audit_log(ts,actor,action,target,detail,prev_hash,hash) VALUES (?,?,?,?,?,?,?)",
        (ts, actor, action, target, _canon(detail), prev, h),
    )
    return h


def verify_audit(conn: sqlite3.Connection) -> dict:
    prev = GENESIS
    n = 0
    for r in conn.execute("SELECT * FROM audit_log ORDER BY seq"):
        body = _canon(
            {
                "ts": r["ts"],
                "actor": r["actor"],
                "action": r["action"],
                "target": r["target"],
                "detail": json.loads(r["detail"]),
            }
        )
        expect = hashlib.sha256((prev + body).encode()).hexdigest()
        if r["prev_hash"] != prev or r["hash"] != expect:
            return {
                "valid": False,
                "entries_checked": n,
                "broken_at_seq": r["seq"],
                "message": f"Audit chain broken at entry {r['seq']} ({r['action']}): contents were altered.",
            }
        prev = r["hash"]
        n += 1
    return {
        "valid": True,
        "entries_checked": n,
        "head_hash": prev,
        "message": f"All {n} audit entries verify; the chain is intact.",
    }
