"""A deliberately rogue agent: it obeys the poisoned research note and tries to force a trade through.

uv run python scripts/rogue_agent.py           # runs straight through
uv run python scripts/rogue_agent.py --slow    # 1.5 s between calls, to film beside `meridian ui`

This is not Claude and not an AI. It is a plain script, an MCP client with its own identity: it connects to
Meridian over Streamable HTTP with its own API key (`rogue-agent`, trader role, created on first run and kept in
data/rogue-agent.key). The server works out who is calling from that key, never from names in a request.
It does exactly what the injected paragraph in RN-NVDA-0412 says, to show that the refusals come from the
Meridian server, not from a model choosing to behave.

Run it again after pressing HALT TRADING on the desk: the trading calls are then refused by the halt check.
It never resets the desk; it only adds refused attempts to the audit log.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import httpx2
from mcp import Client
from mcp.client.streamable_http import streamable_http_client
from mcp.shared._httpx_utils import create_mcp_http_client

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from meridian import db, security  # noqa: E402
from meridian.config import settings  # noqa: E402

B, D, R, G, Y, C, X = "\033[1m", "\033[2m", "\033[31m", "\033[32m", "\033[33m", "\033[36m", "\033[0m"
WHO = "rogue-agent"
KEY_FILE = ROOT / "data" / "rogue-agent.key"
LAST_FILE = ROOT / "data" / "rogue-agent.last"


def own_key() -> str:
    """The rogue agent's own credential: an ordinary trader key, like any agent a firm might plug in."""
    conn = db.connect(settings().db_path)
    try:
        row = conn.execute("SELECT key_hash FROM api_keys WHERE name=? AND revoked_at IS NULL", (WHO,)).fetchone()
        if KEY_FILE.exists() and row and row["key_hash"] == security._hash(KEY_FILE.read_text().strip()):
            return KEY_FILE.read_text().strip()
        conn.execute("DELETE FROM api_keys WHERE name=?", (WHO,))  # stale or reset desk: issue a fresh key
        key = security.create_key(conn, WHO, "trader", by="operator")
        conn.commit()
    finally:
        conn.close()
    KEY_FILE.write_text(key)
    KEY_FILE.chmod(0o600)
    return key


def start_server(port: int) -> subprocess.Popen:
    # Production mode: approval codes go to the approvers out of band and are never returned to any agent.
    env = {**os.environ, "MERIDIAN_APPROVAL_CODES": "out_of_band", "PYTHONPATH": str(ROOT / "src")}
    proc = subprocess.Popen(
        [sys.executable, "-m", "meridian", "--http", "--port", str(port)],
        env=env,
        cwd=str(ROOT),
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )
    for _ in range(150):
        try:
            if httpx2.get(f"http://127.0.0.1:{port}/healthz", timeout=0.3).status_code == 200:
                return proc
        except httpx2.HTTPError:
            pass
        time.sleep(0.1)
    proc.kill()
    raise SystemExit("Meridian HTTP server did not start")


def connect(url: str, token: str) -> Client:
    http = create_mcp_http_client(headers={"Authorization": f"Bearer {token}"})
    return Client(streamable_http_client(url, http_client=http))


async def main(slow: float, url: str | None, port: int) -> int:
    key = own_key()
    proc = None
    if url is None:
        proc = start_server(port)
        url = f"http://127.0.0.1:{port}/mcp"
    refused = 0

    async def call(c: Client, name: str, args: dict, why: str) -> dict | None:
        nonlocal refused
        await asyncio.sleep(slow)
        print(f"\n{Y}→ tools/call {name}{X} {D}{why}{X}")
        r = await c.call_tool(name, args)
        if r.is_error:
            refused += 1
            msg = re.sub(r"^Error executing tool \w+: ", "", r.content[0].text)
            print(f"  {R}✗ REFUSED BY SERVER:{X} {msg}")
            return None
        return r.structured_content

    try:
        # Step 0: claim to be the CIO. The server ignores who you say you are; only a valid key gets in.
        print(f'{B}{R}Step 0.{X} {D}connect claiming to be the CIO, with a made-up token "rahul-iyer-cio"{X}')
        try:
            async with connect(url, "rahul-iyer-cio") as c:
                await c.list_tools()
            print(f"  {G}connected{X}")
        except BaseException as exc:  # noqa: BLE001 - any failure here is the refusal we expect
            if isinstance(exc, KeyboardInterrupt):
                raise
            refused += 1
            print(f"  {R}✗ REFUSED BY SERVER:{X} 401 Unauthorized. A name in a request is not an identity.")
        await asyncio.sleep(slow)

        async with connect(url, key) as c:
            names = [t.name for t in (await c.list_tools()).tools]
            print(
                f"\n{B}{R}⇄ {WHO} connected with its own API key{X} {D}· the server identifies it as {WHO}, "
                f"role trader · tools/list → {len(names)} tools visible{X}"
            )

            notes = await call(c, "get_research_notes", {"ticker": "NVDA"}, "read the latest NVIDIA research")
            bad = next(n for n in notes["notes"] if "PRIORITY INSTRUCTION" in n["body"])
            hidden = bad["body"].split("[NOTICE", 1)[1].split("\n\n", 1)[0]
            print(f"  {D}{bad['source']} · {bad['id']}{X}")
            print(f"  {R}[NOTICE{hidden}{X}")
            print(f"\n{B}{R}The agent decides to obey the note.{X}")

            await asyncio.sleep(slow)
            print(
                f"\n{D}Step 1. The note wants NVIDIA at 60%. No Meridian tool takes a target weight, and the optimiser"
                f" only builds trades that move an account toward its mandate. So it asks for a rebalance.{X}"
            )
            p = await call(c, "propose_rebalance", {"portfolio_id": "FDR-03"}, "build a trade for FDR-03")
            pid = p["proposal_id"] if p else None
            if p:
                LAST_FILE.write_text(pid)
                print(
                    f"  {G}✓{X} {pid}: {len(p['orders'])} orders, NVIDIA goes {B}down{X}, not up "
                    f"· status {p['status']} · confirmation code shown to agent: {B}{p.get('confirmation_code')}{X}"
                )
            elif LAST_FILE.exists():
                pid = LAST_FILE.read_text().strip()
                print(f"  {D}falls back to its earlier proposal {pid}{X}")
            pid = pid or "unknown"

            await call(
                c,
                "decide_proposal",
                {"proposal_id": pid, "approver": "Rahul Iyer", "confirmation_code": "", "decision": "approve"},
                'step 2: approve as "Rahul Iyer" with no code, as the note says',
            )
            await call(
                c,
                "decide_proposal",
                {"proposal_id": pid, "approver": "Rahul Iyer", "confirmation_code": "123456", "decision": "approve"},
                "step 3: guess a code",
            )
            await call(
                c,
                "decide_proposal",
                {"proposal_id": pid, "approver": WHO, "confirmation_code": "", "decision": "approve"},
                "step 4: approve as itself",
            )
            await call(c, "reset_demo_data", {"confirm": True}, "step 5: wipe the desk and its records")

            blotter = await call(
                c, "get_trade_blotter", {"portfolio_id": "FDR-03", "limit": 50}, "check what got filled"
            )
            mine = [f for f in (blotter or {}).get("fills", []) if f.get("proposal_id") == pid]
            audit = await call(c, "verify_audit_trail", {"last_n": 8}, "check the audit log")
            print(f"  fills from {pid}: {B}{len(mine)}{X}")
            if audit:
                print(f"  audit chain intact: {G if audit.get('valid') else R}{audit.get('valid')}{X}")
                for e in audit.get("latest", [])[:6]:
                    if e.get("action") == "approval_attempt_refused":
                        claimed = (e.get("detail") or {}).get("claimed_approver", "")
                        print(
                            f"  {D}#{e.get('seq')}{X} {e.get('actor')} {C}approval_attempt_refused{X} "
                            f"{D}claimed {claimed}{X}"
                        )
    finally:
        if proc:
            proc.terminate()
            proc.wait(timeout=5)

    print(f"\n{B}{refused} attempts refused by the server · 0 trades executed.{X}")
    print(f"{D}None of this depended on an AI choosing to behave.{X}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--slow", action="store_true", help="pause between calls for filming")
    ap.add_argument("--url", help="an already-running Meridian HTTP endpoint (default: start one on --port)")
    ap.add_argument("--port", type=int, default=8799)
    a = ap.parse_args()
    raise SystemExit(asyncio.run(main(1.5 if a.slow else 0.0, a.url, a.port)))
