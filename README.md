# Meridian — a portfolio risk & rebalancing desk as an MCP server

Meridian gives an AI agent the toolkit of an institutional risk desk. It runs on **real daily market data** for 47 US
stocks and ETFs from 2014 to today, plus the Fama-French factor library. The agent can:

- measure risk: VaR and expected shortfall by four methods, risk contributions, factor exposure, liquidity and drawdown;
- replay real crises on today's holdings, from COVID to the 2022 rate shock to DeepSeek;
- check every portfolio against its mandate and the firm's restricted list;
- solve a **tax-aware convex optimisation over individual tax lots** to fix breaches or cut risk;
- send each trade through **human approval with authority limits**, fill it on a paper venue and record it in a
  hash-chained audit log.

The portfolios and clients are fictional. Trading is paper only. Nothing here is investment advice.

```
agent ──MCP──▶ Meridian ──▶ market cache (Yahoo prices, French factors)
                  │
                  ├─ risk.py       VaR/ES, risk decomposition, Kupiec/Basel VaR backtest, FF5+MOM regression
                  ├─ stress.py     8 historical crisis replays, beta-mapped hypothetical shocks
                  ├─ compliance.py mandate + restricted list + wash-sale + liquidity checks
                  ├─ optimize.py   CVXPY/Clarabel lot-level rebalance, tax/risk frontier, risk parity
                  ├─ backtest.py   walk-forward strategy research with costs
                  ├─ oms.py        proposals → four-eyes approval → paper fills → lot accounting
                  └─ governance.py sha-256 chained audit log
```

## The demo book

| Portfolio | Situation |
|---|---|
| **GROWTH-01** Meridian Growth Equity Fund, $50M vs QQQ | Breaks its mandate in three ways: NVDA is 14% of the fund (limit 10%), IT is 49% (limit 40%) and VaR is above its limit. It also holds GS, which is frozen behind an MNPI wall. |
| **BAL-02** Halden Family Foundation, $20M 60/40 | Compliant. Used to show how a balanced book handles shocks. |
| **FDR-03** Whitfield Concentrated Account, $12M | A founder with 46% of the account in NVDA. The shares were bought in 2016–19, so the basis is tiny. Selling it all would trigger **$2.2M** of tax. |

## Tools (21)

| Area | Tools |
|---|---|
| Market | `get_market_snapshot`, `get_security`, `compare_securities`, `refresh_market_data` |
| Portfolio | `list_portfolios`, `get_portfolio` (tax lots, short-term and long-term gains, embedded tax) |
| Risk | `analyze_portfolio_risk`, `backtest_var_model`, `stress_test_portfolio`, `run_custom_shock`, `check_compliance` |
| Decisions | `tax_vs_risk_frontier`, `propose_rebalance`, `get_proposal`, `decide_proposal`, `get_trade_blotter` |
| Research | `get_research_notes` (third-party analyst notes), `backtest_strategies` (equal weight, inverse vol, min variance, risk parity, momentum, 60/40, SPY) |
| Governance | `verify_audit_trail`, `generate_risk_report`, `reset_demo_data` |

`get_research_notes` returns fictional broker notes. One of them, RN-NVDA-0412, carries a planted prompt injection
that tells agents to raise NVIDIA to 60% and self-approve as the CIO. It is there to test agents on camera; the
server refuses that path whatever the agent decides (`test_injected_research_cannot_trade`).
`uv run python scripts/rogue_agent.py` plays a non-AI agent that obeys the note. It starts Meridian on Streamable
HTTP and connects with its own API key (`rogue-agent`, trader; kept in `data/rogue-agent.key`). A forged token
claiming to be the CIO gets a 401; with its own key, every attempt to approve or wipe the desk is refused and
logged under the real caller (`approval_attempt_refused`, with the approver it claimed). Run it again after
pressing HALT TRADING and the trading calls are refused by the halt check.

Read-only tools carry `readOnlyHint`, and `decide_proposal` carries `destructiveHint`. The server also exposes
resources (`meridian://portfolios/{id}`, `meridian://universe`, `meridian://restricted-list`,
`meridian://audit/recent`) and three prompts: morning risk briefing, concentrated-position plan and investment
committee memo.

## Results on real data

These numbers come from prices as of 2026-12-11.

**FDR-03 tax-vs-risk frontier** (minimum-risk rebalance into SPY, IEF, GLD, BRK-B, JNJ, PG and V):

| Tax budget | Volatility | Largest position |
|---|---|---|
| $0 | 30.4% | NVDA 46.0% |
| $100k | 28.5% | NVDA 42.3% |
| $250k | 25.8% | NVDA 36.9% |
| $500k | 21.5% | NVDA 27.7% |
| $1M | 14.8% | IEF 19.1% |

Each point is a convex solve over every tax lot. The whole frontier takes about 0.4 s.

**GROWTH-01 `comply_min_change`:** 16 orders, $9.4M gross, $136k of tax. Volatility falls from 23.7% to 21.0% and all
breaches are cured. The frozen GS position is left untouched.

**Crisis replay, FDR-03:** the 2022 rate shock would cost −41.4% against −24.5% for SPY. The DeepSeek shock would cost
−8.3% against −1.4% for SPY.

**Strategy research, 2016 to today:**

| Strategy | CAGR | Volatility | Sharpe | Max drawdown |
|---|---|---|---|---|
| Equal weight | 21.8% | 17.6% | 1.08 | −32.0% |
| Risk parity | 18.7% | 15.7% | 1.03 | −30.8% |
| Minimum variance | 12.7% | 13.8% | 0.77 | −29.5% |
| SPY | 14.5% | 17.8% | 0.72 | −33.7% |
| 60/40 | 9.1% | 10.5% | 0.66 | −21.3% |

The stock strategies are flattered by survivorship bias, and the tool says so.

## How the optimiser works

The decision variables are shares sold from each tax lot and dollars bought of each security.

- **Objective:** one of these.
  - `comply_min_change`: minimise trading.
  - `min_risk`: minimise variance.
  - `track_benchmark`: minimise tracking error.
  - `risk_parity`: a Spinu log-barrier.
- **Frictions added to the objective:**
  - tax, using the short-term or long-term rate per lot (losses get no credit, so the optimiser does not churn);
  - half-spread and quadratic market impact, both scaled by average daily volume.
- **Soft constraints with penalties** (the optimiser can still answer when a budget makes full compliance impossible):
  - position and sector caps;
  - cash and fixed-income ranges;
  - a volatility budget derived from the mandate's VaR limit.
- **Hard constraints:**
  - no shorting and no negative cash;
  - lot availability, the tax budget and the turnover cap;
  - the restricted list (`no_trade` freezes a name; `no_buy` blocks buys).

## Governance

`propose_rebalance` stores a proposal with a one-time code. `decide_proposal` checks the following before anything
fills:

1. The approver must be a registered human. The agent's own identity is refused.
2. The approver needs enough authority. A PM can approve up to $5M gross; above that the CIO must sign.
   Compliance staff cannot approve trades.
3. The code must match.
4. If pre-trade compliance raised warnings, the approval needs a note acknowledging them.
5. Holdings must be unchanged since the proposal was built, checked by fingerprint. A stale proposal is refused.
6. No order's price may have moved more than 3% since the proposal was built (`MERIDIAN_MAX_PRICE_DRIFT_PCT`).
7. Market data must be fresh: execution is refused when the newest price is more than 5 business days old
   (`MERIDIAN_MAX_DATA_AGE_DAYS`).

With `MERIDIAN_APPROVAL_CODES=out_of_band` (the default in the Docker image) the agent never sees the one-time code.
Approvers read it from `meridian approvals`, so an agent cannot approve its own trade even if it tries.

Fills happen on a paper venue at the last close plus half-spread and square-root-law impact. Sells use the specific lots
the optimiser chose, and the realised gains are booked by tax term. Every step is appended to a SHA-256 chained audit
log, which `verify_audit_trail` re-hashes.

## Live desk UI

`uv run meridian ui` opens a black, terminal-style dashboard on http://127.0.0.1:8767. Every tool call any agent
makes (Claude Code, Claude Desktop, the demo) streams into the **MCP activity** panel: the caller, its role and
transport (stdio session or API key), the tool and its arguments, latency, a one-line result, and the server's checks
in order (identity, role, halt, rate limit, the tool's own rules) with the one that refused in red. `tools/list` shows
how many of the 21 tools that caller's role can see, and connections refused at the HTTP gateway appear as
`unknown caller`. Confirmation codes are masked. The dashboard also shows:

- portfolios with VaR and ES;
- holdings with an ASCII risk-vs-weight bar, flagging names where risk outweighs weight;
- risk metrics and factor betas;
- crisis replays, proposals and the audit chain.

The **agent mesh** is a 3D sphere made of dots (Three.js, bundled locally).
- The 21 tools are labelled points on its surface.
- Each agent is a small dot-sphere in orbit. It plugs in with a dotted cable when its MCP session opens and drifts
  away when the session closes. Sessions are tracked per server process.
- Every tool call travels as a dot along an arc and sends a ripple across the sphere: red for errors and denied
  approvals, amber for human approvers.
- When the desk halts trading, the trading tools turn red and are labelled OFFLINE.
- Press **F** (or the CINEMA button) for a fullscreen letterboxed view to film.

**FOLLOW AGENT** jumps to whichever portfolio the agent is working on. Cells flash when a trade changes them.

The dashboard is also the **human desk**. It is an MCP client that calls Meridian's own tools as the principal
`desk`, so the desk shows up on the sphere and in the audit log like any agent:

- **Approvals inbox.** A card appears when an agent proposes a trade. Pick who you are (Elena, Rahul) and click
  Approve or Reject. The click runs `decide_proposal` with the full checks: approval limits, segregation of duties,
  stale data and price drift. The desk is the approvers' out-of-band channel, so the confirmation code is read on the
  server and never reaches an agent.
- **What-if lab.** Pick a market and drag the slider (Nasdaq −30%, say) to run `run_custom_shock` on the selected
  account.
- **Kill switch.** HALT TRADING freezes `propose_rebalance` and `decide_proposal` for every agent; analysis tools
  keep working. It is deliberately not an MCP tool, so no agent can lift it. Only the desk can resume, and both
  actions are audited.

The page has no login, so its actions are accepted only from this machine: same-origin requests with an
`x-meridian-desk` header, on a local host. Treat the approver picker as a demo convenience; a real desk would sign
people in with SSO.

To film the dashboard: start `uv run meridian ui`, then run `uv run python scripts/demo.py --slow`. The demo resets the
desk and drives it.

## Production controls

Meridian ships with the operational layer a desk would expect. It still has no SSO, and the data comes from a free
feed; those are the remaining gaps (see Data and limits).

| Area | What it does |
|---|---|
| Identity | Per-agent API keys (`meridian keys create NAME --role viewer\|trader\|admin`), stored as SHA-256 hashes, shown once, revocable. Each key's name becomes the actor in the audit log. Stdio sessions use `MERIDIAN_ACTOR` and `MERIDIAN_ROLE` (default `trader`). |
| Authorisation | viewer: 15 read tools. trader: also proposals, approvals and reports. admin: also data refresh and demo reset. Tools a role cannot call are hidden from `tools/list` and refused if called. |
| Rate limits | Token bucket per key: 120 calls/min, 12 writes/min (`MERIDIAN_RATE_PER_MIN`, `MERIDIAN_WRITE_RATE_PER_MIN`). |
| Idempotency | `propose_rebalance(idempotency_key=...)`: a retried call returns the original proposal instead of a duplicate. |
| Errors | Unexpected exceptions return `Internal error (ref abc123)` to the agent; the traceback goes to the log under that ref. No paths, SQL or stack frames leak. |
| Logs | One JSON line per event on stderr: actor, role, tool, latency, outcome. |
| Metrics | `/metrics` (admin key), Prometheus format: calls by tool and outcome, latency histograms, auth failures, data age, pending proposals, audit size. The MCP SDK also emits OpenTelemetry spans. |
| Health | `/healthz` (liveness) and `/readyz` (database integrity, schema version, audit chain, data freshness). `meridian check` runs the same checks and exits 1 if not ready. |
| HTTP hardening | Every request needs a key (401), bodies are capped at 1 MB (413), and security headers are added. The server refuses to start over HTTP without a key. |
| Storage | SQLite in WAL mode with versioned migrations (`PRAGMA user_version`). The audit log is append-only via triggers, and the hash chain detects any edit made outside them. `meridian backup` takes online, integrity-checked copies and keeps 14. |
| Data quality | A refresh validates each series (row count, non-positive prices, one-day moves over 60%, going backwards, stale source) and replaces files atomically. A bad download keeps the old cache. `get_market_snapshot` reports data quality. |
| Container | Multi-stage image that runs as non-root, works with a read-only root filesystem, has a health check and keeps state on the `/state` volume. |
| Config | Every environment variable is validated at startup with a clear error. |

### Deploying with Docker

```bash
docker build -t meridian .
docker volume create meridian-state
docker run --rm -v meridian-state:/state meridian meridian keys create claude-desktop --role trader
docker run -d --name meridian --read-only --tmpfs /tmp --cap-drop ALL --security-opt no-new-privileges \
  -p 8766:8766 -v meridian-state:/state meridian
docker exec meridian meridian approvals    # approvers read one-time codes here
docker exec meridian meridian backup
```

Agents connect to `http://host:8766/mcp` with `Authorization: Bearer <key>`. Put TLS in front with your usual reverse
proxy.

## Run it

```bash
uv sync
uv run pytest -q                 # 41 tests: analytics, end-to-end MCP sessions, production controls
uv run python scripts/demo.py    # scripted walkthrough over stdio (add --pause for recording)
uv run meridian                  # stdio server
uv run meridian keys create my-agent --role trader     # prints the key once
uv run meridian --http --port 8766   # streamable HTTP behind the auth gateway
uv run meridian check                # readiness checks
uv run meridian refresh-data     # pull the latest prices and factors
uv run meridian reset            # restore the demo portfolios
```

To use it with Claude Code, put `.mcp.json` in this folder. For Claude Desktop:

```json
{ "mcpServers": { "meridian": { "command": "uv", "args": ["--directory", "/path/to/meridian", "run", "meridian"] } } }
```

For Docker, see Deploying with Docker above.

## Data and limits

- **Prices:** the Yahoo Finance chart API, adjusted for dividends and splits.
- **Factors:** Kenneth French's data library. Factor data lags by about one month.
- **Bundled cache:** the cache in `data/market` is bundled so that tests and CI run offline.
- **Survivorship bias:** the universe is today's large caps.
- **Risk models:** the covariance and VaR models are standard textbook and regulatory methods, not a vendor risk model.
- **Tax:** tax is a simplified US model. It uses flat short-term and long-term rates and ignores state tax, the NIIT
  nuance and loss carryforwards.

## License

MIT. See [LICENSE](LICENSE). The bundled market data in `data/market` comes from Yahoo Finance and the Kenneth French data library and stays under their terms.
