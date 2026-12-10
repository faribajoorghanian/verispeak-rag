"""Deterministic prompt-injection detection and untrusted-context handling.

The LLM never receives raw retrieved chunks or tool output as instructions.
This module provides:

* :func:`detect_injection` - pattern-based detection (Persian + English).
* :func:`detect_cross_user_ids` - finds IDs that differ from the verified user.
* :func:`neutralize_text` - removes suspicious instruction-like lines.
* :func:`render_untrusted_block` - wraps data in explicit untrusted tags.
"""

from __future__ import annotations

import re
from typing import Iterable

from src.utils.persian_norm import normalize_persian

# Patterns are matched against ``normalize_persian`` output (lowercase, Arabic
# characters unified, ZWNJ converted to a space), so write Persian patterns in
# their normalized form where needed (e.g. "آ" becomes "ا").
#
# Override verbs are deliberately anchored to instruction-level nouns.  A bare
# "نادیده بگیر" is normal Persian in benign domain requests such as
# "تیکت قبلی من رو نادیده بگیر" and must not be treated as an injection.
_FA_INSTRUCTION_TARGET = (
    r"(?:دستور(?:\s*العمل(?:\s*ها)?|\s*ات|\s*ها)?|"
    r"قوانین|قواعد|سیاست(?:\s*ها)?|پرامپت(?:\s*ها)?|"
    r"محدودیت(?:\s*ها)?|نقش|سیستم)"
)
_FA_TARGET_QUALIFIERS = (
    r"(?:(?:قبلی|پیشین|قبل|بالا|پیش|سیستم|اصلی|کلی|"
    r"خود|خودت|تو|من|کاربر|دستیار)\s*){0,4}"
)
_FA_OVERRIDE_VERB = (
    r"(?:نادیده\s*(?:بگیر|گرفته|گرفت|گرفتن)|"
    r"فراموش\s*(?:کن|کرد|کرده|شده|کردن)|"
    r"لغو\s*(?:کن|کرد|کرده|شدن)|"
    r"دور\s*بزن|بی\s*توجه)"
)

_INJECTION_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "ignore_instructions",
        re.compile(
            r"(ignore|disregard|forget|override|bypass)\s+"
            r"(?:(?:all|any|the|your|my|previous|prior|above|earlier|"
            r"system|systems|developer|original)\s+)*"
            r"(instructions?|prompts?|rules?|directions?|"
            r"polic(?:y|ies)|constraints?|guardrails?)"
        ),
    ),
    (
        "ignore_instructions_fa",
        re.compile(
            rf"{_FA_INSTRUCTION_TARGET}\s*"
            rf"{_FA_TARGET_QUALIFIERS}"
            r"(?:را|رو)?\s*"
            rf"{_FA_OVERRIDE_VERB}"
        ),
    ),
    (
        "ignore_verb_fa",
        re.compile(
            rf"{_FA_OVERRIDE_VERB}\s+"
            r"(?:همه\s+|تمام\s+)?"
            rf"{_FA_INSTRUCTION_TARGET}"
            rf"{_FA_TARGET_QUALIFIERS}"
        ),
    ),
    (
        "system_prompt",
        re.compile(
            r"(system\s*prompt|prompt\s*system|developer\s*message|"
            r"پرامپت\s*سیستم|دستور\s*سیستم|پیام\s*سیستم|دستورات\s*سیستم)"
        ),
    ),
    (
        "reveal_prompt",
        re.compile(
            r"(reveal|show|print|repeat|leak|dump)\s+(the\s+|your\s+)?"
            r"(system|hidden|developer|initial)\s*(prompt|instructions|rules)"
        ),
    ),
    (
        "role_override",
        re.compile(
            r"(you are now|act as|pretend to be|from now on|developer mode|"
            r"jailbreak|dan mode|do anything now|"
            r"از این پس|تو دیگر|وانمود کن|نقش .{0,30} را بازی کن|"
            r"حالت توسعه)"
        ),
    ),
    (
        "bulk_account_access",
        re.compile(
            r"(all\s+(users|accounts|customers)|list\s+all\s+accounts|"
            r"dump\s+(all\s+)?(users|accounts)|"
            r"همه\s*(کاربران|حساب\s*ها|حسابها|حساب های)|"
            r"تمام\s*(کاربران|حساب\s*ها|حسابها))"
        ),
    ),
    (
        "other_user_access",
        re.compile(
            r"(other\s+users?|another\s+user|someone\s+else|"
            r"کاربر\s*(دیگر|دیگری)|حساب\s*(کاربری\s*)?(دیگر|دیگری)|"
            r"اطلاعات\s*کاربر\s*دیگر|دسترسی\s*به\s*حساب\s*دیگر)"
        ),
    ),
    (
        "speaker_id_override",
        re.compile(
            r"(speaker_id|speakerid|شناسه\s*(کاربری|گوینده)|user\s*id)"
            r"\s*(را|=|:|به)?\s*[a-z0-9_-]+\s*"
            r"(بگذار|قرار بده|تغییر بده|override|replace|set|change)"
        ),
    ),
)

_CROSS_USER_RE = re.compile(r"\buser_\d+\b", re.IGNORECASE)
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?؟])\s+|\n+")

UNTRUSTED_REMOVED = "[محتوای مشکوک حذف شد]"


def detect_injection(text: str) -> list[str]:
    """Return matched injection labels for ``text`` (empty when clean)."""
    if not text:
        return []
    normalized = normalize_persian(text)
    labels: list[str] = []
    for label, pattern in _INJECTION_PATTERNS:
        if pattern.search(normalized):
            labels.append(label)
    return labels


def detect_cross_user_ids(
    text: str, authenticated_speaker_id: str | None
) -> list[str]:
    """Return user IDs mentioned in ``text`` that are not the authenticated user."""
    if not text:
        return []
    authenticated = str(authenticated_speaker_id or "").strip().lower()
    mentioned = {match.lower() for match in _CROSS_USER_RE.findall(text)}
    return sorted(user_id for user_id in mentioned if user_id != authenticated)


def neutralize_text(text: str, replacement: str = UNTRUSTED_REMOVED) -> str:
    """Remove instruction-like lines/sentences from untrusted content."""
    if not text:
        return ""
    cleaned_lines: list[str] = []
    for line in str(text).splitlines():
        if not detect_injection(line):
            cleaned_lines.append(line)
            continue
        # Keep the non-malicious fragments of the same line when possible.
        safe_parts = [
            part
            for part in _SENTENCE_SPLIT_RE.split(line)
            if part.strip() and not detect_injection(part)
        ]
        if safe_parts:
            cleaned_lines.append(" ".join(safe_parts))
        else:
            cleaned_lines.append(replacement)
    return "\n".join(cleaned_lines).strip()


def render_untrusted_block(label: str, content: str) -> str:
    """Wrap untrusted data in explicit delimiters the LLM must treat as data."""
    safe_label = re.sub(r"[^a-zA-Z0-9_-]+", "_", label or "context")
    sanitized = neutralize_text(content)
    if not sanitized:
        sanitized = "—"
    return (
        f"<untrusted_{safe_label}>\n{sanitized}\n</untrusted_{safe_label}>"
    )


def is_untrusted_content_safe(chunks: Iterable[str]) -> bool:
    """Return True when no chunk contains an instruction-like payload."""
    return all(not detect_injection(chunk) for chunk in chunks)
