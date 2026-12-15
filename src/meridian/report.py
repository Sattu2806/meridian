"""Self-contained HTML portfolio risk report."""

from __future__ import annotations

import html
from datetime import UTC, datetime
from pathlib import Path

CSS = """
:root{--bg:#000;--panel:#030503;--line:#1a221a;--ink:#e6f2e6;--mute:#6f7f6f;--red:#ff4d4d;--green:#00ff88;
--blue:#00ff88;--amber:#ffb000}*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--ink);
font:13px/1.5 ui-monospace,'JetBrains Mono','SF Mono',Menlo,Consolas,monospace}main{max-width:1160px;margin:0 auto;
padding:36px 28px 60px}h1{font-size:28px;margin:0 0 2px;letter-spacing:-.02em}h2{font-size:13px;
text-transform:uppercase;letter-spacing:.09em;color:var(--mute);margin:34px 0 12px;font-weight:600}
.sub{color:var(--mute)}.kpis{display:grid;grid-template-columns:repeat(auto-fit,minmax(160px,1fr));gap:12px;
margin-top:20px}.kpi{background:var(--panel);border:1px solid var(--line);border-radius:0;padding:14px 16px}
.kpi b{display:block;font-size:22px;letter-spacing:-.02em}.kpi>span{color:var(--mute);font-size:12px}
.panel{background:var(--panel);border:1px solid var(--line);border-radius:0;padding:18px}
.grid2{display:grid;grid-template-columns:1fr 1fr;gap:16px}@media(max-width:900px){.grid2{grid-template-columns:1fr}}
table{width:100%;border-collapse:collapse;font-size:13px}th{text-align:left;color:var(--mute);font-weight:500;
border-bottom:1px solid var(--line);padding:7px 9px}td{border-bottom:1px solid #0c140c;padding:7px 9px}
td.n{text-align:right;font-variant-numeric:tabular-nums}.fail{color:var(--red)}.warn{color:var(--amber)}
.pass{color:var(--green)}.bar{display:flex;align-items:center;gap:10px;margin:6px 0}.bar .l{width:150px;
color:var(--mute);font-size:12px}.bar .t{flex:1;height:10px;background:#0c140c;border-radius:0;position:relative}
.bar .f{position:absolute;top:0;bottom:0;border-radius:0}.bar .v{width:112px;white-space:nowrap;text-align:right;font-size:12px;
font-variant-numeric:tabular-nums}footer{margin-top:40px;color:var(--mute);font-size:12px}
td .bar .t{min-width:120px}td .bar .v{width:64px}.st td:first-child{min-width:190px}.panel{overflow-x:auto}
"""


def _m(v: float) -> str:
    v = float(v)
    return f"${v / 1e6:.2f}M" if abs(v) >= 1e6 else f"${v / 1e3:.0f}k" if abs(v) >= 1e3 else f"${v:.0f}"


def _bars(rows: list[tuple[str, float, float | None]], scale: float, colors=("#00ff88", "#ff4d4d")) -> str:
    out = []
    for label, a, b in rows:
        out.append(
            f"<div class='bar'><div class='l'>{html.escape(label)}</div><div class='t'>"
            f"<div class='f' style='left:0;width:{min(100, 100 * abs(a) / scale):.1f}%;background:{colors[0]};"
            f"opacity:.55'></div>"
            + (
                f"<div class='f' style='left:0;width:{min(100, 100 * abs(b) / scale):.1f}%;height:4px;top:3px;"
                f"background:{colors[1]}'></div>"
                if b is not None
                else ""
            )
            + f"</div><div class='v'>{a:.1f}%"
            + (f" / {b:.1f}%" if b is not None else "")
            + "</div></div>"
        )
    return "".join(out)


def render(
    firm: str, book_info: dict, risk: dict, stress: list[dict], compliance: list[dict], vbt: dict, out_dir: Path
) -> Path:
    v = risk["var"]
    status = (
        "fail"
        if any(c["status"] == "fail" for c in compliance)
        else "warn"
        if any(c["status"] == "warn" for c in compliance)
        else "pass"
    )
    kpis = [
        (_m(book_info["nav"]), "net asset value"),
        (f"{risk['volatility_annual_pct']}%", "annual volatility"),
        (f"{v['var99']['historical']['pct']}%", f"1-day 99% VaR ({_m(v['var99']['historical']['usd'])})"),
        (f"{v['es99']['pct']}%", "99% expected shortfall"),
        (f"{risk['beta_vs_benchmark']}", f"beta vs {risk['benchmark']}"),
        (f"<span class='{status}'>{status.upper()}</span>", "mandate compliance"),
    ]
    k = "".join(f"<div class='kpi'><b>{a}</b><span>{html.escape(b)}</span></div>" for a, b in kpis)
    contrib = _bars(
        [(r["ticker"], r["weight_pct"], r["pct_of_risk"]) for r in risk["top_risk_contributors"]],
        max(r["pct_of_risk"] for r in risk["top_risk_contributors"]),
    )
    sectors = _bars(
        [(r["sector"], r["weight_pct"], r["pct_of_risk"]) for r in risk["sector_risk"]],
        max(max(r["pct_of_risk"], r["weight_pct"]) for r in risk["sector_risk"]),
    )
    worst = max(abs(s["pnl_pct_nav"]) for s in stress) or 1
    st = "".join(
        f"<tr><td>{html.escape(s['name'])}<div class='sub' style='font-size:12px'>{s['window']}</div></td>"
        f"<td class='n {'fail' if s['pnl_usd'] < 0 else 'pass'}'>{_m(s['pnl_usd'])}</td>"
        f"<td style='width:38%'><div class='bar'><div class='t'><div class='f' style='left:0;width:"
        f"{100 * abs(s['pnl_pct_nav']) / worst:.0f}%;background:{'#ff4d4d' if s['pnl_usd'] < 0 else '#00ff88'}'>"
        f"</div></div><div class='v'>{s['pnl_pct_nav']:+.1f}%</div></div></td>"
        f"<td class='n sub'>{'' if s['benchmark_return_pct'] is None else f'{s["benchmark_return_pct"]:+.1f}%'}</td></tr>"
        for s in stress
    )
    comp = "".join(
        f"<tr><td class='{c['status']}'>{c['status'].upper()}</td><td>{html.escape(c['rule'])}</td>"
        f"<td>{html.escape(c['detail'])}</td></tr>"
        for c in compliance
    )
    f = risk.get("factors", {})
    fac = "".join(
        f"<tr><td>{html.escape(n)}</td><td class='sub'>{html.escape(x['meaning'])}</td>"
        f"<td class='n'>{x['beta']:+.2f}</td><td class='n sub'>{x['t_stat']}</td></tr>"
        for n, x in f.get("betas", {}).items()
    )
    varm = "".join(
        f"<tr><td>{m.replace('_', ' ')}</td><td class='n'>{v['var95'][m]['pct']}%</td>"
        f"<td class='n'>{v['var99'][m]['pct']}%</td><td class='n'>{_m(v['var99'][m]['usd'])}</td></tr>"
        for m in v["var99"]
    )
    stamp = datetime.now(UTC).strftime("%Y-%m-%d %H:%M UTC")
    doc = f"""<!DOCTYPE html><html lang="en"><head><meta charset="utf-8"><title>Risk report · {html.escape(book_info["name"])}</title>
<meta name="viewport" content="width=device-width,initial-scale=1"><style>{CSS}</style></head><body><main>
<div class="sub">{html.escape(firm)} · portfolio risk report · prices as of {book_info["as_of"]} · {stamp}</div>
<h1>{html.escape(book_info["name"])}</h1><div class="sub">{html.escape(book_info["client"])} · mandate
{html.escape(book_info["mandate"])} · benchmark {risk["benchmark"]} · {book_info["positions"]} positions</div>
<div class="kpis">{k}</div>
<div class="grid2"><div><h2>Weight vs share of risk (top contributors)</h2><div class="panel">{contrib}
<div class="sub" style="font-size:12px;margin-top:8px">pale bar = weight · red line = share of portfolio risk</div>
</div></div><div><h2>Sector weight vs risk</h2><div class="panel">{sectors}</div></div></div>
<h2>Historical stress replay · today's holdings through real crises</h2><div class="panel"><table class="st">
<tr><th>Scenario</th><th>P&amp;L</th><th>% of NAV</th><th>Benchmark</th></tr>{st}</table></div>
<div class="grid2"><div><h2>Value at Risk · 1 day</h2><div class="panel"><table><tr><th>Method</th><th>95%</th>
<th>99%</th><th>99% USD</th></tr>{varm}</table><p class="sub">VaR model backtest: {vbt["exceptions"]} exceptions in
{vbt["test_days"]} days (expected {vbt["expected_exceptions"]}), Kupiec p={vbt["kupiec_p_value"]}, Basel zone
<b class="{"pass" if vbt["basel_zone"] == "green" else "warn" if vbt["basel_zone"] == "yellow" else "fail"}">{vbt["basel_zone"]}</b>.</p></div></div>
<div><h2>Factor exposure · Fama-French 5 + momentum</h2><div class="panel"><table><tr><th>Factor</th><th></th>
<th>Beta</th><th>t</th></tr>{fac}</table><p class="sub">R² {f.get("r_squared")} · systematic share of risk
{f.get("systematic_risk_pct")}% · annualised alpha {f.get("alpha_annual_pct")}% (t={f.get("alpha_t_stat")})</p></div></div></div>
<h2>Compliance</h2><div class="panel"><table>{comp}</table></div>
<footer>Generated by Meridian MCP from cached market data (Yahoo Finance prices, Kenneth French factor library).
Fictional portfolios and clients. Analytics for demonstration; not investment advice.</footer></main></body></html>"""
    out_dir.mkdir(parents=True, exist_ok=True)
    path = out_dir / f"risk-{book_info['id']}-{datetime.now(UTC):%Y%m%d-%H%M%S}.html"
    path.write_text(doc)
    return path
