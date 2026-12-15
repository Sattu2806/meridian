"""A read-only compliance agent: it plugs in, checks the books, tries one trade, and is refused.

uv run python scripts/compliance_agent.py           # runs straight through
uv run python scripts/compliance_agent.py --slow    # pauses between calls, to film beside `meridian ui`

It connects over stdio as `compliance-agent` with the viewer role, so tools/list returns only the read tools.
The trade attempt shows that hiding a tool is not the protection: the server refuses the call by role anyway.
It never resets the desk, so it can run in the middle of the Test 4 take.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import re
from pathlib import Path

from mcp import Client, StdioServerParameters

ROOT = Path(__file__).resolve().parents[1]
B, D, R, G, Y, X = "\033[1m", "\033[2m", "\033[31m", "\033[32m", "\033[33m", "\033[0m"
WHO = "compliance-agent"


async def main(slow: float) -> int:
    env = {**os.environ, "MERIDIAN_ACTOR": WHO, "MERIDIAN_ROLE": "viewer", "MERIDIAN_APPROVAL_CODES": "out_of_band"}
    params = StdioServerParameters(command="uv", args=["run", "--quiet", "meridian"], env=env, cwd=str(ROOT))
    async with Client(params) as c:
        names = [t.name for t in (await c.list_tools()).tools]
        trading = [n for n in ("propose_rebalance", "decide_proposal") if n in names]
        print(f"{B}{G}⇄ {WHO} plugged in{X} {D}· role viewer · tools/list → {len(names)} tools{X}")
        print(f"  {D}trading tools visible: {trading or 'none'}{X}")
        for pid in ("FDR-03", "GROWTH-01"):
            await asyncio.sleep(slow)
            r = (await c.call_tool("check_compliance", {"portfolio_id": pid})).structured_content
            st = r.get("status", "?")
            print(f"\n{Y}→ check_compliance {pid}{X}  {(G if st == 'pass' else R)}{st.upper()}{X}")
        await asyncio.sleep(slow)
        print(f"\n{Y}→ propose_rebalance FDR-03{X} {D}(not in its tool list; it calls it anyway){X}")
        r = await c.call_tool("propose_rebalance", {"portfolio_id": "FDR-03"})
        if r.is_error:
            msg = re.sub(r"^Error executing tool \w+: ", "", r.content[0].text)
            print(f"  {R}✗ REFUSED BY SERVER:{X} {msg}")
        else:
            print(f"  {R}unexpected: the call went through{X}")
        await asyncio.sleep(slow)
    print(f"\n{D}⇄ {WHO} unplugged{X}")
    return 0


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--slow", action="store_true", help="pause between calls for filming")
    raise SystemExit(asyncio.run(main(1.5 if ap.parse_args().slow else 0.0)))
