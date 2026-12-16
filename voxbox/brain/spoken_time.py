from __future__ import annotations

import datetime as dt
import re

_ONES: dict[str, int] = {
    "zero": 0, "oh": 0, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
    "eleven": 11, "twelve": 12, "thirteen": 13, "fourteen": 14, "fifteen": 15,
    "sixteen": 16, "seventeen": 17, "eighteen": 18, "nineteen": 19,
}
_TENS: dict[str, int] = {
    "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50,
    "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90,
}
_SCALES: dict[str, int] = {"hundred": 100, "thousand": 1000}
_SMALL_WORDS: dict[str, float] = {"a": 1.0, "an": 1.0, "couple": 2.0, "half": 0.5, "quarter": 0.25}
_WEEKDAYS: dict[str, int] = {
    "monday": 0, "tuesday": 1, "wednesday": 2, "thursday": 3,
    "friday": 4, "saturday": 5, "sunday": 6,
}
_UNIT_SECONDS: dict[str, int] = {
    "s": 1, "sec": 1, "secs": 1, "second": 1, "seconds": 1,
    "m": 60, "min": 60, "mins": 60, "minute": 60, "minutes": 60,
    "h": 3600, "hr": 3600, "hrs": 3600, "hour": 3600, "hours": 3600,
}
_DAYPART_HOURS: dict[str, tuple[int, int]] = {
    "morning": (9, 0), "afternoon": (14, 0), "evening": (18, 0), "night": (20, 0),
}
_NUM_WORD = (
    r"(?:\d+(?:\.\d+)?|zero|oh|one|two|three|four|five|six|seven|eight|nine|ten|"
    r"eleven|twelve|thirteen|fourteen|fifteen|sixteen|seventeen|eighteen|nineteen|"
    r"twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety|hundred|thousand|"
    r"a|an|couple|half|quarter|and|of)"
)
_UNIT_RE_PART = r"(?:hours?|hrs?|h|minutes?|mins?|m|seconds?|secs?|s)"
_DUR_CHUNK_RE = re.compile(
    rf"(?P<num>(?:{_NUM_WORD}(?:[\s-]+{_NUM_WORD})*))\s*(?P<unit>{_UNIT_RE_PART})\b",
    re.IGNORECASE,
)
_TRAILING_HALF_RE = re.compile(r"^\s*(?:and\s+)?(?:a\s+)?half\b", re.IGNORECASE)
_CLOCK_COLON_RE = re.compile(r"^(?P<h>\d{1,2}):(?P<m>\d{2})$")
_CLOCK_COMPACT_RE = re.compile(r"^(?P<digits>\d{3,4})$")
_AMPMS_RE = re.compile(
    r"(?:\s*(?P<ap>a\.?m\.?|p\.?m\.?)|\s+(?P<dp>in\s+the\s+(?:morning|afternoon|evening)|at\s+night))\s*$",
    re.IGNORECASE,
)
_REL_HALF_QUARTER_RE = re.compile(
    r"^(?P<frac>half|quarter)\s+(?:past|after|to)\s+(?P<hour>.+)$", re.IGNORECASE
)

def _normalize(text: str) -> str:
    return re.sub(r"[?!.,]+$", "", text.strip()).strip()


def format_clock(when: dt.datetime) -> str:
    hour_12 = when.strftime("%I").lstrip("0") or "12"
    return f"{hour_12}:{when.strftime('%M %p')}"


def format_when_with_date(when: dt.datetime, now: dt.datetime) -> str:
    """Clock for same-day times, weekday + date + clock for any other day."""
    clock = format_clock(when)
    if when.date() == now.date():
        return clock
    return f"{when.strftime('%a')} {when.day} {when.strftime('%b')} at {clock}"


def _plural(count: int, word: str) -> str:
    return f"{count} {word}" + ("" if count == 1 else "s")


def parse_spoken_number(text: str) -> float | None:
    """Parse digits or English number words (including half/quarter/couple) into float."""
    cleaned = text.strip().lower().replace("-", " ")
    if not cleaned:
        return None
    if re.fullmatch(r"\d+(?:\.\d+)?", cleaned):
        return float(cleaned)
    half_match = re.fullmatch(r"(.+?)\s+and\s+(?:a\s+)?half", cleaned)
    if half_match:
        base = parse_spoken_number(half_match.group(1))
        return (base + 0.5) if base is not None else None
    tokens = [t for t in cleaned.split() if t not in {"and", "of"}]
    if tokens and tokens[0] in _SMALL_WORDS and (len(tokens) == 1 or (len(tokens) == 2 and tokens[1] in {"a", "an"})):
        return _SMALL_WORDS[tokens[0]]
    if len(tokens) == 2 and tokens[0] in {"a", "an"} and tokens[1] in _SMALL_WORDS:
        return _SMALL_WORDS[tokens[1]]
    return _parse_integer_words(tokens)


def _parse_integer_words(tokens: list[str]) -> float | None:
    total = 0
    current = 0
    seen = False
    for tok in tokens:
        if tok in _ONES:
            current += _ONES[tok]
            seen = True
            continue
        if tok in _TENS:
            current += _TENS[tok]
            seen = True
            continue
        if tok in {"a", "an"} and not seen:
            current += 1
            seen = True
            continue
        if tok == "hundred":
            current = (current or 1) * 100
            seen = True
            continue
        if tok == "thousand":
            total += (current or 1) * 1000
            current = 0
            seen = True
            continue
        return None
    return float(total + current) if seen else None


def parse_duration_seconds(text: str) -> int | None:
    """Parse spoken or numeric durations like 'one hour and a half' or '5m 30s'."""
    cleaned = re.sub(r"^(?:for|about)\s+", "", text.strip().lower())
    cleaned = cleaned.replace("-", " ")
    total = 0.0
    pos = 0
    matched_any = False
    for m in _DUR_CHUNK_RE.finditer(cleaned):
        between = cleaned[pos : m.start()].strip()
        if between and between not in {"and", ","}:
            return None
        num = parse_spoken_number(m.group("num"))
        unit = _UNIT_SECONDS.get(m.group("unit").lower())
        if num is None or unit is None:
            return None
        total += num * unit
        pos = m.end()
        matched_any = True
        if hm := _TRAILING_HALF_RE.match(cleaned[pos:]):
            total += 0.5 * unit
            pos += hm.end()
    if not matched_any or cleaned[pos:].strip():
        return None
    secs = int(round(total))
    return secs if secs > 0 else None


def _parse_spoken_clock_tokens(tokens: list[str]) -> tuple[int, int, bool] | None:
    if not tokens:
        return None
    # Try splitting into (hour_tokens, minute_tokens) at every boundary.
    if "oh" in tokens:
        idx = tokens.index("oh")
        h_val = parse_spoken_number(" ".join(tokens[:idx]))
        m_val = parse_spoken_number(" ".join(tokens[idx + 1 :]))
        if h_val is not None and m_val is not None and 0 <= h_val <= 23 and 0 <= m_val < 10:
            return int(h_val), int(m_val), int(h_val) >= 13
    for split in range(len(tokens), 0, -1):
        h_val = parse_spoken_number(" ".join(tokens[:split]))
        if h_val is None or not h_val.is_integer() or not (0 <= int(h_val) <= 23):
            continue
        if split == len(tokens):
            return int(h_val), 0, int(h_val) >= 13
        m_val = parse_spoken_number(" ".join(tokens[split:]))
        if m_val is not None and m_val.is_integer() and 0 <= int(m_val) <= 59:
            return int(h_val), int(m_val), int(h_val) >= 13
    return None


def parse_clock_time(text: str) -> tuple[int, int, bool] | None:
    """Return (hour24, minute, explicit_ampm_or_24h) or None."""
    s = re.sub(r"\bo['’]?clock\b", "", text.strip().lower()).strip()
    if s == "noon":
        return 12, 0, True
    if s == "midnight":
        return 0, 0, True
    ap: str | None = None
    if m := _AMPMS_RE.search(s):
        raw_ap = (m.group("ap") or "").replace(".", "").lower()
        dp = (m.group("dp") or "").lower()
        ap = raw_ap or ("am" if "morning" in dp else "pm")
        s = s[: m.start()].strip()
    parsed = _parse_clock_core(s)
    if parsed is None:
        return None
    h, minute, explicit = parsed
    if ap == "pm" and 1 <= h <= 11:
        h += 12
    elif ap == "am" and h == 12:
        h = 0
    return h, minute, bool(explicit or ap is not None)


def _parse_clock_core(s: str) -> tuple[int, int, bool] | None:
    if m := _REL_HALF_QUARTER_RE.match(s):
        base = parse_spoken_number(m.group("hour"))
        if base is None or not base.is_integer() or not (1 <= int(base) <= 23):
            return None
        h = int(base)
        frac = m.group("frac").lower()
        if "to" in s.lower():
            return ((h - 1) if h > 1 else 12), 45, h >= 13
        return h, (30 if frac == "half" else 15), h >= 13
    if m := _CLOCK_COLON_RE.match(s):
        h, minute = int(m.group("h")), int(m.group("m"))
        if 0 <= h <= 23 and 0 <= minute <= 59:
            return h, minute, h >= 13 or m.group("h").startswith("0")
        return None
    if m := _CLOCK_COMPACT_RE.match(s):
        d = m.group("digits")
        h, minute = int(d[:-2]), int(d[-2:])
        if 0 <= h <= 23 and 0 <= minute <= 59:
            return h, minute, h >= 13 or len(d) == 4
        return None
    tokens = s.replace("-", " ").split()
    return _parse_spoken_clock_tokens(tokens)


def resolve_clock_dt(
    hour: int,
    minute: int,
    explicit: bool,
    now: dt.datetime,
    target_date: dt.date | None = None,
) -> dt.datetime:
    """Resolve (hour, minute) into the next matching local datetime."""
    if target_date is not None:
        cand = dt.datetime(target_date.year, target_date.month, target_date.day, hour, minute, tzinfo=now.tzinfo)
        if not explicit and hour < 12 and target_date == now.date() and cand <= now:
            cand_pm = cand + dt.timedelta(hours=12)
            if cand_pm > now:
                return cand_pm
        return cand
    today = now.date()
    candidates = [dt.datetime(today.year, today.month, today.day, hour, minute, tzinfo=now.tzinfo)]
    if not explicit and hour < 12:
        candidates.append(candidates[0] + dt.timedelta(hours=12))
    candidates.append(candidates[0] + dt.timedelta(days=1))
    for cand in candidates:
        if cand > now:
            return cand
    return candidates[-1]


def _resolve_day_expr(day_str: str, now: dt.datetime) -> dt.date | None:
    s = day_str.strip().lower()
    if s in {"today", "tonight", "this"}:
        return now.date()
    if s == "tomorrow":
        return now.date() + dt.timedelta(days=1)
    s_clean = re.sub(r"^on\s+", "", s)
    if s_clean in _WEEKDAYS:
        delta = (_WEEKDAYS[s_clean] - now.weekday()) % 7 or 7
        return now.date() + dt.timedelta(days=delta)
    return None


def parse_time_shift(text: str) -> int | None:
    """Parse 'five minutes earlier', '-5 min', '+1 hour' or 'half an hour later' as seconds."""
    s = re.sub(r"^(?:correction[,:\s]+|actually\b[,:\s]*|no\b[,:\s]*|wait\b[,:\s]*)", "", text.strip(), flags=re.I)
    s = s.strip().lower()
    sign = 0
    if m := re.fullmatch(r"(?P<sign>[+-])\s*(?P<rest>.+)", s):
        sign = -1 if m.group("sign") == "-" else 1
        s = m.group("rest").strip()
    if m := re.fullmatch(r"(?P<amount>.+?)\s*(?P<dir>earlier|later)", s):
        if sign:
            return None
        sign = -1 if m.group("dir") == "earlier" else 1
        s = m.group("amount").strip()
    if not sign:
        return None
    half = re.fullmatch(r"half\s+(?:an?\s+)?(?P<unit>hour|hr|minute|min)s?", s)
    if half:
        unit = half.group("unit").lower()
        return sign * (1800 if unit.startswith("h") else 30)
    secs = parse_duration_seconds(s)
    return sign * secs if secs else None


def resolve_day_date(day_expr: str, now: dt.datetime) -> dt.date | None:
    """Public wrapper for resolving a day-only expression to a local date."""
    return _resolve_day_expr(day_expr, now)


def resolve_when(expr: str, now: dt.datetime) -> dt.datetime | None:
    """Resolve relative or clock+day time expressions for reminders."""
    s = expr.strip()
    if m := re.fullmatch(r"in\s+(?P<d>.+)|(?P<d2>.+?)\s+from\s+now", s, re.IGNORECASE):
        secs = parse_duration_seconds(m.group("d") or m.group("d2"))
        return (now + dt.timedelta(seconds=secs)) if secs else None
    if m := re.fullmatch(
        r"(?P<day>today|tomorrow|tonight|(?:on\s+)?(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday))"
        r"(?:\s+(?:at\s+(?P<clk>.+)|(?P<dp>morning|afternoon|evening|night)))?",
        s,
        re.IGNORECASE,
    ):
        tdate = _resolve_day_expr(m.group("day"), now)
        if tdate is None:
            return None
        if m.group("clk"):
            clk = parse_clock_time(m.group("clk"))
            return resolve_clock_dt(clk[0], clk[1], clk[2], now, target_date=tdate) if clk else None
        dp = (m.group("dp") or ("evening" if m.group("day").lower() == "tonight" else "morning")).lower()
        h, minute = _DAYPART_HOURS[dp]
        return resolve_clock_dt(h, minute, True, now, target_date=tdate)
    if m := re.fullmatch(r"this\s+(?P<dp>morning|afternoon|evening)", s, re.IGNORECASE):
        h, minute = _DAYPART_HOURS[m.group("dp").lower()]
        return resolve_clock_dt(h, minute, True, now, target_date=now.date())
    clk_str = re.sub(r"^at\s+", "", s, flags=re.IGNORECASE)
    if clk := parse_clock_time(clk_str):
        return resolve_clock_dt(clk[0], clk[1], clk[2], now)
    return None
