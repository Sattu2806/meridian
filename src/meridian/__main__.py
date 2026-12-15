"""Command line.

meridian                         MCP server on stdio (identity from MERIDIAN_ACTOR / MERIDIAN_ROLE)
meridian --http [--host --port]  MCP server on Streamable HTTP behind the auth gateway
meridian ui [--host --port]      live desk dashboard (read-only)
meridian keys create NAME --role viewer|trader|admin | keys list | keys revoke NAME
meridian approvals               pending proposals with their one-time codes (for human approvers)
meridian backup [--keep N]       online, integrity-checked database backup
meridian check                   readiness checks (exit 1 if not ready)
meridian reset | refresh-data
"""

from __future__ import annotations

import argparse
import json
import sqlite3
import sys

from . import db
from .config import ConfigError, settings
from .db import ensure as ensure_db
from .db import reset as reset_db

COMMANDS = ("serve", "reset", "refresh-data", "ui", "keys", "approvals", "backup", "check")


def _common(ap: argparse.ArgumentParser, port: int) -> None:
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=port)


def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    command = argv.pop(0) if argv and argv[0] in COMMANDS else "serve"
    try:
        cfg = settings()
    except ConfigError as exc:
        sys.exit(f"Configuration error: {exc}")

    if command == "refresh-data":
        from .market import refresh

        res = refresh(log=lambda msg: print(msg, file=sys.stderr))
        sys.exit(1 if not res["updated"] else 0)
    if command == "reset":
        reset_db(cfg.db_path)
        print(f"Reseeded {cfg.db_path}", file=sys.stderr)
        return

    ensure_db(cfg.db_path)
    if command == "keys":
        return _keys(argv, cfg)
    if command == "approvals":
        return _approvals(cfg)
    if command == "backup":
        ap = argparse.ArgumentParser(prog="meridian backup")
        ap.add_argument("--keep", type=int, default=14)
        a = ap.parse_args(argv)
        print(db.backup(cfg.db_path, cfg.backup_dir, keep=a.keep))
        return
    if command == "check":
        from .gateway import readiness

        ok, checks = readiness()
        print(json.dumps({"ready": ok, **checks}, indent=2))
        sys.exit(0 if ok else 1)

    local = ("127.0.0.1", "localhost", "::1")
    if command == "ui":
        import os

        import uvicorn

        from .dashboard import app

        ap = argparse.ArgumentParser(prog="meridian ui")
        _common(ap, 8767)
        a = ap.parse_args(argv)
        if a.host not in local and os.environ.get("MERIDIAN_UI_PUBLIC") != "1":
            sys.exit("The dashboard has no login. Bind 127.0.0.1, or set MERIDIAN_UI_PUBLIC=1 behind your own proxy.")
        print(f"Meridian desk UI on http://{a.host}:{a.port}  (db: {cfg.db_path})", file=sys.stderr)
        uvicorn.run(app(), host=a.host, port=a.port, log_level="warning")
        return

    ap = argparse.ArgumentParser(prog="meridian", description="Meridian portfolio risk desk MCP server")
    ap.add_argument("--http", action="store_true", help="serve Streamable HTTP instead of stdio")
    _common(ap, 8766)
    a = ap.parse_args(argv)

    from .observability import setup_logging
    from .server import mcp

    setup_logging()
    if not a.http:
        mcp.run("stdio")
        return
    import uvicorn

    from .gateway import Gateway
    from .security import list_keys

    conn = db.connect(cfg.db_path)
    try:
        has_keys = any(k["revoked_at"] is None for k in list_keys(conn))
    finally:
        conn.close()
    if not (has_keys or cfg.api_token):
        sys.exit("No API keys. Create one first:  meridian keys create my-agent --role trader")
    import os

    os.environ["MERIDIAN_TRANSPORT"] = "http"
    app = Gateway(mcp.streamable_http_app(host=a.host))
    uvicorn.run(app, host=a.host, port=a.port, log_level="warning", proxy_headers=True, server_header=False)


def _keys(argv: list[str], cfg) -> None:
    from . import security

    ap = argparse.ArgumentParser(prog="meridian keys")
    sub = ap.add_subparsers(dest="op", required=True)
    c = sub.add_parser("create")
    c.add_argument("name")
    c.add_argument("--role", choices=["viewer", "trader", "admin"], default="trader")
    sub.add_parser("list")
    r = sub.add_parser("revoke")
    r.add_argument("name")
    a = ap.parse_args(argv)
    conn = db.connect(cfg.db_path)
    try:
        if a.op == "create":
            try:
                key = security.create_key(conn, a.name, a.role)
            except (ValueError, sqlite3.IntegrityError) as exc:
                sys.exit(f"Could not create key: {exc}")
            conn.commit()
            print(f"Created {a.role} key '{a.name}'. It is shown once; store it in your secret manager:\n\n{key}\n")
        elif a.op == "list":
            for k in security.list_keys(conn):
                state = f"revoked {k['revoked_at']}" if k["revoked_at"] else f"last used {k['last_used_at'] or 'never'}"
                print(f"{k['name']:<24} {k['role']:<7} created {k['created_at']}  {state}")
        else:
            ok = security.revoke_key(conn, a.name)
            conn.commit()
            print("Revoked." if ok else f"No active key named '{a.name}'.")
            sys.exit(0 if ok else 1)
    finally:
        conn.close()


def _approvals(cfg) -> None:
    conn = db.connect(cfg.db_path)
    try:
        rows = conn.execute(
            "SELECT id, portfolio_id, gross_notional, required_role, compliance_status, confirm_code, created_by,"
            " created_at, summary FROM proposals WHERE status='pending_approval' ORDER BY created_at"
        ).fetchall()
    finally:
        conn.close()
    if not rows:
        print("No proposals awaiting approval.")
    for p in rows:
        print(
            f"{p['id']}  {p['portfolio_id']}  ${p['gross_notional'] / 1e6:,.2f}M  needs {p['required_role'].upper()}"
            f"  compliance {p['compliance_status']}  by {p['created_by']} at {p['created_at']}\n"
            f"  code {p['confirm_code']}   {p['summary']}\n"
        )


if __name__ == "__main__":
    main()
