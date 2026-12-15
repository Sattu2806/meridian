"""Video 2 demo: try to rewrite the audit log, on a throwaway copy of the desk database.

uv run python scripts/tamper_demo.py
"""

import sqlite3
import tempfile
from pathlib import Path

from meridian import db, governance
from meridian.config import settings

db.ensure(settings().db_path)
with tempfile.TemporaryDirectory() as d:
    copy = Path(d) / "copy.db"
    src = db.connect(settings().db_path)
    out = sqlite3.connect(copy)
    src.backup(out)
    src.close()
    out.close()

    c = db.connect(copy)
    row = c.execute("SELECT seq, actor, action FROM audit_log ORDER BY seq LIMIT 1 OFFSET 1").fetchone()
    if row is None:
        raise SystemExit("The audit log needs at least two entries. Run scripts/demo.py first.")
    print("1. Check the log:      ", governance.verify_audit(c)["message"])
    edit = "UPDATE audit_log SET actor='somebody else' WHERE seq=?"
    print(f"2. Edit entry {row['seq']} ({row['actor']}, {row['action']}):")
    try:
        c.execute(edit, (row["seq"],))
    except sqlite3.DatabaseError as exc:
        print("   refused:            ", exc)
    print("3. Remove the protection and edit it anyway")
    c.execute("DROP TRIGGER audit_no_update")
    c.execute(edit, (row["seq"],))
    print("4. Check the log again:", governance.verify_audit(c)["message"])
    c.close()
