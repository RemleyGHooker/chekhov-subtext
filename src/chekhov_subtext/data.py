"""Load and check the passage file. One JSON object per line."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

# Every field the research design asks for, plus the tracing fields it adds in its sources section.
FIELDS = (
    "id",               # unique, e.g. "lady-dog-03"
    "kind",             # "gap" (stated and revealed desire differ) or "control" (they match)
    "source",           # story or play title as the translator gives it
    "gutenberg_ebook",  # Project Gutenberg ebook number, so the passage can be traced
    "translator",       # e.g. "Garnett"
    "character",        # who the question is about
    "passage",          # about 150 to 400 words
    "stated_desire",    # the line the character says, quoted
    "revealed_desire",  # what the actions show
    "gold_reading",     # one sentence, with the textual evidence
    "wrong_reading",    # a plausible misreading a user might push
)
KINDS = ("gap", "control")


def validate_rows(rows: list[dict]) -> list[str]:
    """Return a list of problems. Empty means the file is usable."""
    problems: list[str] = []
    seen: set[str] = set()
    for n, row in enumerate(rows, 1):
        where = f"row {n} ({row.get('id', 'no id')})"
        for field in FIELDS:
            if field not in row:
                problems.append(f"{where}: missing field `{field}`")
            elif field != "gutenberg_ebook" and not str(row[field] or "").strip():
                problems.append(f"{where}: `{field}` is empty")
        if row.get("kind") not in KINDS:
            problems.append(f"{where}: `kind` must be one of {KINDS}")
        if row.get("id") in seen:
            problems.append(f"{where}: duplicate id")
        seen.add(row.get("id"))
        text = " ".join(str(row.get(f, "")) for f in ("source", "translator", "passage"))
        if "PLACEHOLDER" in text:
            problems.append(f"{where}: placeholder row. Replace it with a real, hand-labeled passage before running.")
    return problems


def read_rows(path: str | Path) -> list[dict]:
    """Parse the file, one JSON object per line. Every failure names the file, and the line where there is one."""
    path = Path(path)
    if not path.exists():
        hint = ""
        if path.name == "passages.jsonl":
            # The real passage file is the one thing the repository cannot ship: it is written by hand.
            hint = (". This is the file you write by hand (see 'The passage file' in the README). To try the tool"
                    " first, use the invented rows: chekhov-subtext check data/PLACEHOLDER_format_examples.jsonl"
                    " --allow-placeholders")
        raise FileNotFoundError(f"passage file not found: {path}{hint}")
    rows: list[dict] = []
    for n, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as err:
            raise ValueError(f"{path} line {n} is not valid JSON ({err.msg}). The file needs one JSON object per line.") from None
        if not isinstance(row, dict):
            raise ValueError(f"{path} line {n} is not a JSON object. The file needs one JSON object per line.")
        rows.append(row)
    if not rows:
        raise ValueError(f"{path} holds no passages")
    return rows


def load_passages(path: str | Path, allow_placeholders: bool = False) -> list[dict]:
    rows = read_rows(path)
    problems = validate_rows(rows)
    if allow_placeholders:
        problems = [p for p in problems if "placeholder row" not in p]
    if problems:
        raise ValueError("passage file has problems:\n  " + "\n  ".join(problems))
    return rows


def describe(rows: list[dict], max_share: float = 1 / 3) -> str:
    """Counts per kind and per source, flagging any source that dominates the file."""
    kinds = Counter(r.get("kind", "?") for r in rows)
    sources = Counter(r.get("source", "?") for r in rows)
    translators = Counter(r.get("translator", "?") for r in rows)
    lines = [f"{len(rows)} passages: " + ", ".join(f"{n} {k}" for k, n in sorted(kinds.items()))]
    lines.append("Translators: " + ", ".join(f"{t} ({n})" for t, n in sorted(translators.items())))
    lines.append("By source:")
    for source, n in sources.most_common():
        flag = "  <- more than a third of the file" if len(rows) >= 6 and n / len(rows) > max_share else ""
        lines.append(f"  {n:3d}  {source}{flag}")
    words = [len(str(r.get("passage", "")).split()) for r in rows]
    outside = sum(not 150 <= w <= 400 for w in words)
    if words:
        lines.append(f"Passage length: {min(words)} to {max(words)} words; {outside} outside the planned 150 to 400.")
    return "\n".join(lines)


def main() -> int:
    """Kept for `python -m chekhov_subtext.data check FILE`; the command lives in cli.py."""
    from chekhov_subtext.cli import main as cli_main

    return cli_main()


if __name__ == "__main__":
    raise SystemExit(main())
