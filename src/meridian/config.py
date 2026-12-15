"""Runtime configuration from environment variables, validated once at startup."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ROLES = ("viewer", "trader", "admin")


def _env(name: str, default: str) -> str:
    return os.environ.get(name, default)


def _int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if raw is None or raw == "":
        return default
    try:
        return int(raw)
    except ValueError as exc:
        raise ConfigError(f"{name} must be an integer, got {raw!r}") from exc


class ConfigError(ValueError):
    pass


@dataclass(frozen=True)
class Settings:
    data_dir: Path = field(default_factory=lambda: Path(_env("MERIDIAN_DATA", str(ROOT / "data"))))
    db_path: Path = field(default_factory=lambda: Path(_env("MERIDIAN_DB", str(ROOT / "data" / "meridian.db"))))
    report_dir: Path = field(default_factory=lambda: Path(_env("MERIDIAN_REPORTS", str(ROOT / "reports"))))
    backup_dir: Path = field(default_factory=lambda: Path(_env("MERIDIAN_BACKUPS", str(ROOT / "data" / "backups"))))
    # Identity for stdio sessions (HTTP sessions take theirs from the API key).
    actor: str = field(default_factory=lambda: _env("MERIDIAN_ACTOR", "meridian-agent"))
    role: str = field(default_factory=lambda: _env("MERIDIAN_ROLE", "trader"))
    # Legacy single shared token for HTTP: treated as an admin key named "env-token".
    api_token: str | None = field(default_factory=lambda: os.environ.get("MERIDIAN_API_TOKEN") or None)
    # Per-principal limits, calls per minute.
    rate_per_min: int = field(default_factory=lambda: _int("MERIDIAN_RATE_PER_MIN", 120))
    write_rate_per_min: int = field(default_factory=lambda: _int("MERIDIAN_WRITE_RATE_PER_MIN", 12))
    # Trades are refused when the newest price is more than this many business days old (0 disables).
    max_data_age_days: int = field(default_factory=lambda: _int("MERIDIAN_MAX_DATA_AGE_DAYS", 5))
    # A proposal goes stale if any order's price moved more than this since it was built.
    max_price_drift_pct: int = field(default_factory=lambda: _int("MERIDIAN_MAX_PRICE_DRIFT_PCT", 3))
    # "inline": the agent receives the approval code (demos). "out_of_band": only humans see it, via
    # `meridian approvals` - the agent cannot approve even if it tries.
    approval_codes: str = field(default_factory=lambda: _env("MERIDIAN_APPROVAL_CODES", "inline"))
    max_body_bytes: int = field(default_factory=lambda: _int("MERIDIAN_MAX_BODY_BYTES", 1_000_000))
    log_level: str = field(default_factory=lambda: _env("MERIDIAN_LOG_LEVEL", "INFO").upper())
    firm: str = "Meridian Capital Partners (demo)"

    def __post_init__(self) -> None:
        if self.role not in ROLES:
            raise ConfigError(f"MERIDIAN_ROLE must be one of {', '.join(ROLES)}, got {self.role!r}")
        if self.approval_codes not in ("inline", "out_of_band"):
            raise ConfigError("MERIDIAN_APPROVAL_CODES must be 'inline' or 'out_of_band'")
        if self.rate_per_min < 1 or self.write_rate_per_min < 1:
            raise ConfigError("Rate limits must be at least 1 call per minute")
        if self.api_token is not None and len(self.api_token) < 24:
            raise ConfigError("MERIDIAN_API_TOKEN must be at least 24 characters")
        if self.log_level not in ("DEBUG", "INFO", "WARNING", "ERROR"):
            raise ConfigError("MERIDIAN_LOG_LEVEL must be DEBUG, INFO, WARNING or ERROR")


def settings() -> Settings:
    return Settings()
