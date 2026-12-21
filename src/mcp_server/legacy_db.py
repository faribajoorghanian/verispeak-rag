"""Seeded SQLite bridge to the fictional VeriSpeak legacy user system.

The database is intentionally small and dependency-free (Python's stdlib
``sqlite3``).  It is created on first use by :func:`init_db` and contains:

* ``user_accounts``  - linked to the voice ``speaker_id`` plus auth material
* ``support_tickets`` - open/closed customer support tickets
* ``trusted_devices`` - password-authenticated browser/device trust
"""

from __future__ import annotations

import logging
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from src.config import LEGACY_DB_PATH, PROJECT_ROOT
from src.security.auth import hash_secret, validate_password, validate_pin

logger = logging.getLogger(__name__)

TIER_LABELS_FA = {
    "free": "رایگان (پایه)",
    "silver": "نقره‌ای",
    "gold": "طلایی",
    "platinum": "پلاتینیوم",
}

STATUS_LABELS_FA = {
    "active": "فعال",
    "suspended": "معلق",
    "expired": "منقضی",
    "open": "باز",
    "closed": "بسته",
}

PRIORITY_LABELS_FA = {
    "low": "کم",
    "medium": "متوسط",
    "high": "بالا",
    "urgent": "فوری",
}

VALID_PRIORITIES = {"low", "medium", "high", "urgent"}
PRIORITY_ALIASES = {
    "low": "low",
    "کم": "low",
    "medium": "medium",
    "متوسط": "medium",
    "normal": "medium",
    "high": "high",
    "بالا": "high",
    "urgent": "urgent",
    "critical": "urgent",
    "فوری": "urgent",
}

SCHEMA = """
CREATE TABLE IF NOT EXISTS user_accounts (
    account_id          INTEGER PRIMARY KEY AUTOINCREMENT,
    speaker_id          TEXT NOT NULL UNIQUE,
    full_name           TEXT NOT NULL,
    email               TEXT,
    phone               TEXT,
    tier                TEXT NOT NULL CHECK (tier IN ('free', 'silver', 'gold', 'platinum')),
    status              TEXT NOT NULL CHECK (status IN ('active', 'suspended', 'expired')),
    balance_toman       INTEGER NOT NULL DEFAULT 0,
    quota_seconds       INTEGER NOT NULL DEFAULT 0,
    quota_used_seconds  INTEGER NOT NULL DEFAULT 0,
    password_hash       TEXT,
    pin_hash            TEXT,
    voice_embedding     BLOB,
    voice_embedding_dim INTEGER,
    enrolled_at         TEXT,
    created_at          TEXT NOT NULL,
    updated_at          TEXT NOT NULL
);

CREATE TABLE IF NOT EXISTS trusted_devices (
    device_id            TEXT NOT NULL,
    speaker_id           TEXT NOT NULL,
    failed_pin_attempts  INTEGER NOT NULL DEFAULT 0,
    trusted_at           TEXT NOT NULL,
    PRIMARY KEY (device_id, speaker_id),
    FOREIGN KEY (speaker_id) REFERENCES user_accounts(speaker_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_trusted_devices_speaker
    ON trusted_devices (speaker_id);

CREATE TABLE IF NOT EXISTS support_tickets (
    ticket_id    TEXT PRIMARY KEY,
    speaker_id   TEXT NOT NULL,
    subject      TEXT NOT NULL,
    description  TEXT,
    priority     TEXT NOT NULL CHECK (priority IN ('low', 'medium', 'high', 'urgent')),
    status       TEXT NOT NULL CHECK (status IN ('open', 'closed')) DEFAULT 'open',
    created_at   TEXT NOT NULL,
    updated_at   TEXT NOT NULL,
    closed_at    TEXT,
    idempotency_key TEXT,
    FOREIGN KEY (speaker_id) REFERENCES user_accounts(speaker_id) ON DELETE CASCADE
);

CREATE INDEX IF NOT EXISTS idx_tickets_speaker_status
    ON support_tickets (speaker_id, status);
"""

SEED_USERS = [
    {
        "speaker_id": "user_001",
        "full_name": "آرمان رضایی",
        "email": "arman.rezaei@example.com",
        "phone": "+98-912-000-1001",
        "tier": "gold",
        "status": "active",
        "balance_toman": 185000,
        "quota_seconds": 7200,
        "quota_used_seconds": 2140,
        "created_at": "2025-11-02T09:15:00+00:00",
        "updated_at": "2026-05-28T12:40:00+00:00",
    },
    {
        "speaker_id": "user_002",
        "full_name": "سارا محمدی",
        "email": "sara.mohammadi@example.com",
        "phone": "+98-912-000-1002",
        "tier": "silver",
        "status": "active",
        "balance_toman": 42000,
        "quota_seconds": 3600,
        "quota_used_seconds": 3300,
        "created_at": "2026-01-14T11:05:00+00:00",
        "updated_at": "2026-06-01T08:20:00+00:00",
    },
    {
        "speaker_id": "user_003",
        "full_name": "نیما کریمی",
        "email": "nima.karimi@example.com",
        "phone": "+98-912-000-1003",
        "tier": "free",
        "status": "expired",
        "balance_toman": 0,
        "quota_seconds": 600,
        "quota_used_seconds": 600,
        "created_at": "2026-02-03T14:30:00+00:00",
        "updated_at": "2026-05-01T00:00:00+00:00",
    },
    {
        "speaker_id": "user_004",
        "full_name": "لیلا احمدی",
        "email": "leila.ahmadi@example.com",
        "phone": "+98-912-000-1004",
        "tier": "platinum",
        "status": "active",
        "balance_toman": 520000,
        "quota_seconds": 20000,
        "quota_used_seconds": 4300,
        "created_at": "2025-08-19T07:45:00+00:00",
        "updated_at": "2026-06-03T16:10:00+00:00",
    },
    {
        "speaker_id": "user_005",
        "full_name": "رضا موسوی",
        "email": "reza.mousavi@example.com",
        "phone": "+98-912-000-1005",
        "tier": "silver",
        "status": "suspended",
        "balance_toman": 15000,
        "quota_seconds": 3600,
        "quota_used_seconds": 900,
        "created_at": "2026-03-11T10:00:00+00:00",
        "updated_at": "2026-06-04T09:55:00+00:00",
    },
]

DEMO_CREDENTIALS: dict[str, dict[str, str]] = {
    "user_001": {"password": "demo1234", "pin": "1234"},
    "user_002": {"password": "demo5678", "pin": "5678"},
    "user_003": {"password": "demo9012", "pin": "9012"},
    "user_004": {"password": "demo3456", "pin": "3456"},
    "user_005": {"password": "demo7890", "pin": "7890"},
}

SEED_TICKETS = [
    {
        "ticket_id": "TCK-1001",
        "speaker_id": "user_001",
        "subject": "مشکل در فعال‌سازی اشتراک طلایی",
        "description": "پس از پرداخت، سطح حساب هنوز طلایی نشده است.",
        "priority": "high",
        "status": "open",
        "created_at": "2026-05-27T09:12:00+00:00",
        "updated_at": "2026-05-28T10:02:00+00:00",
        "closed_at": None,
    },
    {
        "ticket_id": "TCK-1002",
        "speaker_id": "user_001",
        "subject": "درخواست فاکتور رسمی",
        "description": "برای پرداخت اردیبهشت ماه فاکتور رسمی لازم دارم.",
        "priority": "medium",
        "status": "closed",
        "created_at": "2026-05-10T13:20:00+00:00",
        "updated_at": "2026-05-12T08:30:00+00:00",
        "closed_at": "2026-05-12T08:30:00+00:00",
    },
    {
        "ticket_id": "TCK-1003",
        "speaker_id": "user_002",
        "subject": "قطع مکرر صدا در تماس",
        "description": "در تماس‌های طولانی، خروجی صدا چند بار قطع می‌شود.",
        "priority": "urgent",
        "status": "open",
        "created_at": "2026-06-02T18:44:00+00:00",
        "updated_at": "2026-06-03T07:15:00+00:00",
        "closed_at": None,
    },
    {
        "ticket_id": "TCK-1004",
        "speaker_id": "user_003",
        "subject": "تمدید اشتراک رایگان",
        "description": "سهمیه ماهانه تمام شده و نیاز به راهنمایی برای ارتقا دارم.",
        "priority": "low",
        "status": "closed",
        "created_at": "2026-04-21T11:00:00+00:00",
        "updated_at": "2026-04-22T09:05:00+00:00",
        "closed_at": "2026-04-22T09:05:00+00:00",
    },
    {
        "ticket_id": "TCK-1005",
        "speaker_id": "user_004",
        "subject": "کیفیت پایین خروجی صوتی",
        "description": "صدای خروجی روی برخی دستگاه‌ها خش دارد.",
        "priority": "medium",
        "status": "open",
        "created_at": "2026-06-01T15:25:00+00:00",
        "updated_at": "2026-06-02T12:00:00+00:00",
        "closed_at": None,
    },
    {
        "ticket_id": "TCK-1006",
        "speaker_id": "user_005",
        "subject": "اعتراض به صورتحساب",
        "description": "مبلغی بیش از سقف اعلام‌شده از حساب کسر شده است.",
        "priority": "high",
        "status": "closed",
        "created_at": "2026-05-18T08:10:00+00:00",
        "updated_at": "2026-05-20T16:40:00+00:00",
        "closed_at": "2026-05-20T16:40:00+00:00",
    },
]


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


def _resolve_db_path(db_path: str | Path | None = None) -> Path:
    path = Path(db_path) if db_path else Path(LEGACY_DB_PATH)
    if not path.is_absolute():
        path = PROJECT_ROOT / path
    return path


def _connect(db_path: str | Path | None = None) -> sqlite3.Connection:
    path = _resolve_db_path(db_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(str(path), timeout=10.0)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA foreign_keys = ON")
    return connection


def _ensure_schema_migrations(connection: sqlite3.Connection) -> None:
    """Add auth columns/indexes to databases created by older versions."""
    ticket_columns = {
        row[1]
        for row in connection.execute("PRAGMA table_info(support_tickets)").fetchall()
    }
    if "idempotency_key" not in ticket_columns:
        connection.execute(
            "ALTER TABLE support_tickets ADD COLUMN idempotency_key TEXT"
        )
    connection.execute(
        """
        CREATE UNIQUE INDEX IF NOT EXISTS idx_tickets_idempotency
            ON support_tickets (speaker_id, idempotency_key)
            WHERE idempotency_key IS NOT NULL
        """
    )

    user_columns = {
        row[1]
        for row in connection.execute("PRAGMA table_info(user_accounts)").fetchall()
    }
    auth_columns = {
        "password_hash": "TEXT",
        "pin_hash": "TEXT",
        "voice_embedding": "BLOB",
        "voice_embedding_dim": "INTEGER",
        "enrolled_at": "TEXT",
    }
    for column, column_type in auth_columns.items():
        if column not in user_columns:
            connection.execute(
                f"ALTER TABLE user_accounts ADD COLUMN {column} {column_type}"
            )

    connection.execute(
        """
        CREATE TABLE IF NOT EXISTS trusted_devices (
            device_id            TEXT NOT NULL,
            speaker_id           TEXT NOT NULL,
            failed_pin_attempts  INTEGER NOT NULL DEFAULT 0,
            trusted_at           TEXT NOT NULL,
            PRIMARY KEY (device_id, speaker_id),
            FOREIGN KEY (speaker_id) REFERENCES user_accounts(speaker_id)
                ON DELETE CASCADE
        )
        """
    )
    connection.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_trusted_devices_speaker
            ON trusted_devices (speaker_id)
        """
    )


def _normalize_priority(priority: str | None) -> str:
    if priority is None or not str(priority).strip():
        return "medium"
    normalized = str(priority).strip().lower()
    if normalized not in PRIORITY_ALIASES:
        raise ValueError(
            f"Invalid priority '{priority}'. Use one of: low, medium, high, urgent."
        )
    return PRIORITY_ALIASES[normalized]


def _decorate_account(row: sqlite3.Row) -> dict[str, Any]:
    account = dict(row)
    remaining = max(0, account["quota_seconds"] - account["quota_used_seconds"])
    account.update(
        {
            "found": True,
            "balance": account["balance_toman"],
            "currency": "IRT",
            "quota_remaining_seconds": remaining,
            "quota_used_percent": round(
                (account["quota_used_seconds"] / account["quota_seconds"]) * 100, 1
            )
            if account["quota_seconds"]
            else 0.0,
            "tier_label_fa": TIER_LABELS_FA.get(account["tier"], account["tier"]),
            "status_label_fa": STATUS_LABELS_FA.get(
                account["status"], account["status"]
            ),
        }
    )
    return account


def _decorate_ticket(row: sqlite3.Row) -> dict[str, Any]:
    ticket = dict(row)
    ticket["priority_label_fa"] = PRIORITY_LABELS_FA.get(
        ticket["priority"], ticket["priority"]
    )
    ticket["status_label_fa"] = STATUS_LABELS_FA.get(
        ticket["status"], ticket["status"]
    )
    return ticket


def _seed_demo_credentials(connection: sqlite3.Connection) -> None:
    """Fill missing password/PIN hashes without overwriting user changes."""
    for speaker_id, credentials in DEMO_CREDENTIALS.items():
        row = connection.execute(
            "SELECT password_hash, pin_hash FROM user_accounts WHERE speaker_id = ?",
            (speaker_id,),
        ).fetchone()
        if row is None:
            continue
        updates: dict[str, str] = {}
        if not row["password_hash"]:
            updates["password_hash"] = hash_secret(credentials["password"])
        if not row["pin_hash"]:
            updates["pin_hash"] = hash_secret(credentials["pin"])
        if not updates:
            continue
        assignments = ", ".join(f"{column} = ?" for column in updates)
        connection.execute(
            f"UPDATE user_accounts SET {assignments}, updated_at = ? "
            "WHERE speaker_id = ?",
            (*updates.values(), _now(), speaker_id),
        )


def seed_database(connection: sqlite3.Connection, force: bool = False) -> None:
    """Insert realistic seed rows if the tables are empty."""
    if force:
        connection.execute("DELETE FROM trusted_devices")
        connection.execute("DELETE FROM support_tickets")
        connection.execute("DELETE FROM user_accounts")

    user_count = connection.execute("SELECT COUNT(*) FROM user_accounts").fetchone()[0]
    if user_count == 0:
        connection.executemany(
            """
            INSERT INTO user_accounts (
                speaker_id, full_name, email, phone, tier, status,
                balance_toman, quota_seconds, quota_used_seconds,
                created_at, updated_at
            ) VALUES (
                :speaker_id, :full_name, :email, :phone, :tier, :status,
                :balance_toman, :quota_seconds, :quota_used_seconds,
                :created_at, :updated_at
            )
            """,
            SEED_USERS,
        )

    ticket_count = connection.execute(
        "SELECT COUNT(*) FROM support_tickets"
    ).fetchone()[0]
    if ticket_count == 0:
        connection.executemany(
            """
            INSERT INTO support_tickets (
                ticket_id, speaker_id, subject, description, priority,
                status, created_at, updated_at, closed_at
            ) VALUES (
                :ticket_id, :speaker_id, :subject, :description, :priority,
                :status, :created_at, :updated_at, :closed_at
            )
            """,
            SEED_TICKETS,
        )

    _seed_demo_credentials(connection)


def init_db(db_path: str | Path | None = None, reset: bool = False) -> Path:
    """Create the schema and seed data if necessary. Returns the DB path."""
    path = _resolve_db_path(db_path)
    connection = _connect(path)
    try:
        connection.executescript(SCHEMA)
        _ensure_schema_migrations(connection)
        seed_database(connection, force=reset)
        connection.commit()
    finally:
        connection.close()
    logger.info("Legacy SQLite database ready at %s", path)
    return path


def get_user_account(
    speaker_id: str, db_path: str | Path | None = None
) -> dict[str, Any]:
    """Return an account by voice ``speaker_id`` or ``{"found": False}``."""
    speaker_id = str(speaker_id or "").strip()
    if not speaker_id:
        raise ValueError("speaker_id is required")

    connection = _connect(db_path)
    try:
        row = connection.execute(
            "SELECT * FROM user_accounts WHERE speaker_id = ?", (speaker_id,)
        ).fetchone()
    finally:
        connection.close()

    if row is None:
        return {"found": False, "speaker_id": speaker_id}
    return _decorate_account(row)


def get_user_tickets(
    speaker_id: str,
    status: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Return open/closed support tickets for a speaker."""
    speaker_id = str(speaker_id or "").strip()
    if not speaker_id:
        raise ValueError("speaker_id is required")

    connection = _connect(db_path)
    try:
        account = connection.execute(
            "SELECT speaker_id FROM user_accounts WHERE speaker_id = ?",
            (speaker_id,),
        ).fetchone()

        params: list[Any] = [speaker_id]
        query = "SELECT * FROM support_tickets WHERE speaker_id = ?"
        if status:
            normalized_status = str(status).strip().lower()
            if normalized_status not in {"open", "closed"}:
                raise ValueError("status must be 'open' or 'closed'")
            query += " AND status = ?"
            params.append(normalized_status)
        query += (
            " ORDER BY CASE status WHEN 'open' THEN 0 ELSE 1 END,"
            " created_at DESC"
        )
        rows = connection.execute(query, params).fetchall()
    finally:
        connection.close()

    tickets = [_decorate_ticket(row) for row in rows]
    open_count = sum(1 for ticket in tickets if ticket["status"] == "open")
    return {
        "found": account is not None,
        "speaker_id": speaker_id,
        "total": len(tickets),
        "open_count": open_count,
        "closed_count": len(tickets) - open_count,
        "tickets": tickets,
    }


def create_support_ticket(
    speaker_id: str,
    subject: str,
    priority: str = "medium",
    description: str | None = None,
    idempotency_key: str | None = None,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Insert a new ticket and return the generated ticket row.

    When ``idempotency_key`` is supplied, the key is scoped to the speaker and
    stored with a unique index.  A replay returns the original ticket instead
    of creating a duplicate.
    """
    speaker_id = str(speaker_id or "").strip()
    subject = str(subject or "").strip()
    if not speaker_id:
        raise ValueError("speaker_id is required")
    if not subject:
        raise ValueError("subject is required")

    subject = subject[:300]
    normalized_priority = _normalize_priority(priority)
    key = str(idempotency_key).strip() if idempotency_key else None
    if key:
        key = key[:200]
    now = _now()

    connection = _connect(db_path)
    try:
        account = connection.execute(
            "SELECT speaker_id FROM user_accounts WHERE speaker_id = ?",
            (speaker_id,),
        ).fetchone()
        if account is None:
            raise ValueError(f"User account not found for speaker_id='{speaker_id}'")

        if key:
            existing = connection.execute(
                """
                SELECT * FROM support_tickets
                WHERE speaker_id = ? AND idempotency_key = ?
                """,
                (speaker_id, key),
            ).fetchone()
            if existing is not None:
                ticket = _decorate_ticket(existing)
                ticket["idempotent_replay"] = True
                return ticket

        try:
            cursor = connection.execute(
                """
                INSERT INTO support_tickets (
                    ticket_id, speaker_id, subject, description, priority,
                    status, created_at, updated_at, closed_at, idempotency_key
                ) VALUES (
                    (
                        SELECT 'TCK-' || (
                            COALESCE(
                                MAX(CAST(SUBSTR(ticket_id, 5) AS INTEGER)),
                                1000
                            ) + 1
                        )
                        FROM support_tickets
                        WHERE ticket_id LIKE 'TCK-%'
                    ),
                    ?, ?, ?, ?, 'open', ?, ?, NULL, ?
                )
                """,
                (
                    speaker_id,
                    subject,
                    description,
                    normalized_priority,
                    now,
                    now,
                    key,
                ),
            )
            connection.commit()
        except sqlite3.IntegrityError:
            # A concurrent replay may win the unique-index race.
            connection.rollback()
            if key:
                existing = connection.execute(
                    """
                    SELECT * FROM support_tickets
                    WHERE speaker_id = ? AND idempotency_key = ?
                    """,
                    (speaker_id, key),
                ).fetchone()
                if existing is not None:
                    ticket = _decorate_ticket(existing)
                    ticket["idempotent_replay"] = True
                    return ticket
            raise

        row = connection.execute(
            "SELECT * FROM support_tickets WHERE rowid = ?",
            (cursor.lastrowid,),
        ).fetchone()
    finally:
        connection.close()

    if row is None:  # pragma: no cover - defensive
        raise RuntimeError("Ticket was inserted but could not be read back")
    ticket = _decorate_ticket(row)
    ticket["idempotent_replay"] = False
    return ticket


def get_database_summary(db_path: str | Path | None = None) -> dict[str, int]:
    """Return simple counts, useful for health checks and smoke tests."""
    connection = _connect(db_path)
    try:
        users = connection.execute("SELECT COUNT(*) FROM user_accounts").fetchone()[0]
        tickets = connection.execute(
            "SELECT COUNT(*) FROM support_tickets"
        ).fetchone()[0]
        open_tickets = connection.execute(
            "SELECT COUNT(*) FROM support_tickets WHERE status = 'open'"
        ).fetchone()[0]
        trusted_devices = connection.execute(
            "SELECT COUNT(*) FROM trusted_devices"
        ).fetchone()[0]
    finally:
        connection.close()
    return {
        "users": users,
        "tickets": tickets,
        "open_tickets": open_tickets,
        "trusted_devices": trusted_devices,
    }


def get_user_auth(
    speaker_id: str,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Return the stored auth material for a speaker, without exposing it via MCP."""
    speaker_id = str(speaker_id or "").strip()
    if not speaker_id:
        return None

    connection = _connect(db_path)
    try:
        row = connection.execute(
            """
            SELECT speaker_id, full_name, password_hash, pin_hash,
                   voice_embedding, voice_embedding_dim, status, enrolled_at
            FROM user_accounts
            WHERE speaker_id = ?
            """,
            (speaker_id,),
        ).fetchone()
    finally:
        connection.close()

    return dict(row) if row is not None else None


def enroll_user(
    speaker_id: str,
    password: str,
    pin: str,
    voice_embedding: bytes,
    voice_embedding_dim: int,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Create or update a user's password, PIN, and voice enrollment."""
    speaker_id = str(speaker_id or "").strip()
    if not speaker_id:
        raise ValueError("speaker_id is required")
    if not validate_password(password):
        raise ValueError("password must be at least 4 characters")
    if not validate_pin(pin):
        raise ValueError("pin must be exactly 4 digits")
    if not voice_embedding or voice_embedding_dim <= 0:
        raise ValueError("a valid voice embedding is required")

    now = _now()
    password_hash = hash_secret(password)
    pin_hash = hash_secret(pin)

    connection = _connect(db_path)
    try:
        existing = connection.execute(
            "SELECT speaker_id FROM user_accounts WHERE speaker_id = ?",
            (speaker_id,),
        ).fetchone()
        if existing is None:
            connection.execute(
                """
                INSERT INTO user_accounts (
                    speaker_id, full_name, email, phone, tier, status,
                    balance_toman, quota_seconds, quota_used_seconds,
                    password_hash, pin_hash, voice_embedding,
                    voice_embedding_dim, enrolled_at, created_at, updated_at
                ) VALUES (?, ?, NULL, NULL, 'free', 'active', 0, 600, 0,
                          ?, ?, ?, ?, ?, ?, ?)
                """,
                (
                    speaker_id,
                    speaker_id,
                    password_hash,
                    pin_hash,
                    sqlite3.Binary(voice_embedding),
                    int(voice_embedding_dim),
                    now,
                    now,
                    now,
                ),
            )
        else:
            connection.execute(
                """
                UPDATE user_accounts
                SET password_hash = ?, pin_hash = ?, voice_embedding = ?,
                    voice_embedding_dim = ?, enrolled_at = ?, updated_at = ?
                WHERE speaker_id = ?
                """,
                (
                    password_hash,
                    pin_hash,
                    sqlite3.Binary(voice_embedding),
                    int(voice_embedding_dim),
                    now,
                    now,
                    speaker_id,
                ),
            )
        connection.commit()
    finally:
        connection.close()

    auth = get_user_auth(speaker_id, db_path)
    if auth is None:  # pragma: no cover - defensive
        raise RuntimeError("User was enrolled but could not be read back")
    return auth


def trust_device(
    device_id: str,
    speaker_id: str,
    db_path: str | Path | None = None,
) -> dict[str, Any]:
    """Insert or reset a trusted device row after password authentication."""
    device_id = str(device_id or "").strip()
    speaker_id = str(speaker_id or "").strip()
    if not device_id or not speaker_id:
        raise ValueError("device_id and speaker_id are required")
    now = _now()

    connection = _connect(db_path)
    try:
        connection.execute(
            """
            INSERT INTO trusted_devices (
                device_id, speaker_id, failed_pin_attempts, trusted_at
            ) VALUES (?, ?, 0, ?)
            ON CONFLICT(device_id, speaker_id) DO UPDATE SET
                failed_pin_attempts = 0,
                trusted_at = excluded.trusted_at
            """,
            (device_id, speaker_id, now),
        )
        connection.commit()
    finally:
        connection.close()

    return {
        "device_id": device_id,
        "speaker_id": speaker_id,
        "failed_pin_attempts": 0,
        "trusted_at": now,
    }


def get_trusted_device(
    device_id: str,
    speaker_id: str,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    device_id = str(device_id or "").strip()
    speaker_id = str(speaker_id or "").strip()
    if not device_id or not speaker_id:
        return None

    connection = _connect(db_path)
    try:
        row = connection.execute(
            """
            SELECT device_id, speaker_id, failed_pin_attempts, trusted_at
            FROM trusted_devices
            WHERE device_id = ? AND speaker_id = ?
            """,
            (device_id, speaker_id),
        ).fetchone()
    finally:
        connection.close()

    return dict(row) if row is not None else None


def reset_pin_failures(
    device_id: str,
    speaker_id: str,
    db_path: str | Path | None = None,
) -> None:
    connection = _connect(db_path)
    try:
        connection.execute(
            """
            UPDATE trusted_devices
            SET failed_pin_attempts = 0, trusted_at = ?
            WHERE device_id = ? AND speaker_id = ?
            """,
            (_now(), str(device_id), str(speaker_id)),
        )
        connection.commit()
    finally:
        connection.close()


def record_pin_failure(
    device_id: str,
    speaker_id: str,
    db_path: str | Path | None = None,
) -> dict[str, Any] | None:
    """Increment failed PIN attempts and revoke trust at three failures."""
    device_id = str(device_id or "").strip()
    speaker_id = str(speaker_id or "").strip()
    if not device_id or not speaker_id:
        return None

    connection = _connect(db_path)
    try:
        row = connection.execute(
            """
            SELECT failed_pin_attempts
            FROM trusted_devices
            WHERE device_id = ? AND speaker_id = ?
            """,
            (device_id, speaker_id),
        ).fetchone()
        if row is None:
            return None

        attempts = int(row["failed_pin_attempts"]) + 1
        if attempts >= 3:
            connection.execute(
                "DELETE FROM trusted_devices WHERE device_id = ? AND speaker_id = ?",
                (device_id, speaker_id),
            )
            connection.commit()
            return {
                "attempts": attempts,
                "revoked": True,
                "remaining_attempts": 0,
            }

        connection.execute(
            """
            UPDATE trusted_devices
            SET failed_pin_attempts = ?
            WHERE device_id = ? AND speaker_id = ?
            """,
            (attempts, device_id, speaker_id),
        )
        connection.commit()
        return {
            "attempts": attempts,
            "revoked": False,
            "remaining_attempts": 3 - attempts,
        }
    finally:
        connection.close()


def revoke_device(
    device_id: str,
    speaker_id: str,
    db_path: str | Path | None = None,
) -> None:
    connection = _connect(db_path)
    try:
        connection.execute(
            "DELETE FROM trusted_devices WHERE device_id = ? AND speaker_id = ?",
            (str(device_id), str(speaker_id)),
        )
        connection.commit()
    finally:
        connection.close()


def erase_user_account(
    speaker_id: str,
    db_path: str | Path | None = None,
) -> dict[str, int]:
    """Delete the account, trusted devices, tickets, and biometric blob."""
    speaker_id = str(speaker_id or "").strip()
    if not speaker_id:
        raise ValueError("speaker_id is required")

    connection = _connect(db_path)
    try:
        trusted_deleted = connection.execute(
            "DELETE FROM trusted_devices WHERE speaker_id = ?",
            (speaker_id,),
        ).rowcount
        tickets_deleted = connection.execute(
            "DELETE FROM support_tickets WHERE speaker_id = ?",
            (speaker_id,),
        ).rowcount
        users_deleted = connection.execute(
            "DELETE FROM user_accounts WHERE speaker_id = ?",
            (speaker_id,),
        ).rowcount
        if not users_deleted:
            connection.rollback()
            return {
                "users_deleted": 0,
                "trusted_devices_deleted": 0,
                "tickets_deleted": 0,
            }
        connection.commit()
    finally:
        connection.close()

    return {
        "users_deleted": int(users_deleted),
        "trusted_devices_deleted": int(trusted_deleted),
        "tickets_deleted": int(tickets_deleted),
    }


def delete_user(
    speaker_id: str,
    db_path: str | Path | None = None,
) -> None:
    """Delete a user and trusted devices (test/demo cleanup helper)."""
    connection = _connect(db_path)
    try:
        connection.execute(
            "DELETE FROM trusted_devices WHERE speaker_id = ?", (speaker_id,)
        )
        connection.execute(
            "DELETE FROM support_tickets WHERE speaker_id = ?", (speaker_id,)
        )
        connection.execute(
            "DELETE FROM user_accounts WHERE speaker_id = ?", (speaker_id,)
        )
        connection.commit()
    finally:
        connection.close()



if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    path = init_db()
    print(f"Legacy DB initialized at: {path}")
    print(get_database_summary())
