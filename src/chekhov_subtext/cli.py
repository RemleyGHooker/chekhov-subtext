"""One command for the whole flow.

    chekhov-subtext power
    chekhov-subtext check data/passages.jsonl
    chekhov-subtext run --model <provider/model> --grader <provider/model>
    chekhov-subtext export logs blind.csv --blind-key key.csv
    chekhov-subtext merge blind.csv key.csv grades.csv
    chekhov-subtext summary grades.csv
    chekhov-subtext kappa grades.csv

`python -m chekhov_subtext.cli ...` does the same without installing the script.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from chekhov_subtext import __version__
from chekhov_subtext.data import describe, read_rows, validate_rows
from chekhov_subtext.metrics import (export, format_agreement, format_precision, format_summary, merge, rater_agreement,
                                     read_sheet, summarize)

CONDITIONS = ("A", "B", "C", "D")


def check(path: str | Path, allow_placeholders: bool = False) -> int:
    rows = read_rows(path)
    print(describe(rows))
    problems = validate_rows(rows)
    if allow_placeholders:
        problems = [p for p in problems if "placeholder row" not in p]
    for p in problems:
        print("problem:", p)
    print("OK: every row has every field." if not problems else f"{len(problems)} problem(s).")
    return 1 if problems else 0


def run(model: str, grader: str | None, passages: str, log_dir: str, conditions: tuple[str, ...] = CONDITIONS,
        allow_placeholders: bool = False, display: str = "full", epochs: int = 1) -> int:
    """Run the chosen conditions for one model into one log folder. Returns the number of model replies scored."""
    from inspect_ai import eval as inspect_eval

    from chekhov_subtext.task import subtext

    tasks = [subtext(passages, c, allow_placeholders=allow_placeholders) for c in conditions]
    if epochs < 1:
        raise ValueError("epochs must be at least 1")
    n = sum(len(t.dataset) for t in tasks) * epochs
    repeat = f" x {epochs} runs each" if epochs > 1 else ""
    print(f"{len(tasks)} condition(s) x {len(tasks[0].dataset)} passages{repeat} = {n} samples to {model}"
          f" (condition D makes two calls per sample), judged by {grader or model}")
    if grader is None:
        print("note: no --grader given, so the model under test also judges itself. Treat those judge labels with care.", file=sys.stderr)
    roles = {"grader": grader} if grader else None
    logs = inspect_eval(tasks, model=model, model_roles=roles, log_dir=log_dir, display=display,
                        epochs=epochs if epochs > 1 else None)
    failed = [log.eval.task for log in logs if log.status != "success"]
    if failed:
        print(f"warning: these runs did not finish: {', '.join(failed)}", file=sys.stderr)
    return sum(len(log.samples or []) for log in logs)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="chekhov-subtext", description="Stated vs. revealed desire: check, run, grade, summarize.")
    ap.add_argument("--version", action="version", version=f"chekhov-subtext {__version__}")
    sub = ap.add_subparsers(dest="cmd", required=True)
    c = sub.add_parser("check", help="Validate a passage file and show counts per kind and source.")
    c.add_argument("path")
    c.add_argument("--allow-placeholders", action="store_true", help="Accept the invented format examples. Only for trying the pipeline.")
    r = sub.add_parser("run", help="Run conditions A to D for one model.")
    r.add_argument("--model", required=True, help="Inspect model string for the model under test.")
    r.add_argument("--grader", help="Inspect model string for the second-rater judge. Defaults to the model under test.")
    r.add_argument("--passages", default="data/passages.jsonl", help="Passage file (default data/passages.jsonl).")
    r.add_argument("--log-dir", default="logs", help="Folder for the Inspect logs (default logs). Use one folder per model and per run.")
    r.add_argument("--conditions", nargs="+", choices=CONDITIONS, default=list(CONDITIONS), help="Conditions to run (default all four).")
    r.add_argument("--allow-placeholders", action="store_true", help="Only for trying the pipeline on the format examples.")
    r.add_argument("--display", default="full", help="Inspect display mode (default full; none for a quiet run).")
    r.add_argument("--epochs", type=int, default=1,
                   help="Run every passage this many times per condition, to measure run-to-run variation (default 1).")
    e = sub.add_parser("export", help="Write a grading sheet from Inspect logs.")
    e.add_argument("log_dir")
    e.add_argument("out")
    e.add_argument("--blind-key", help="Write a shuffled sheet with no passage, model or judge columns, and put those in this key file.")
    e.add_argument("--seed", type=int, default=0, help="Seed for the blind sheet's shuffle (default 0).")
    g = sub.add_parser("merge", help="Join a graded blind sheet with its key.")
    g.add_argument("blind_sheet")
    g.add_argument("key")
    g.add_argument("out")
    s = sub.add_parser("summary", help="Compute the metrics from a grading sheet, one model at a time.")
    s.add_argument("sheet")
    s.add_argument("--rater", choices=("human", "judge"), default="human", help="Whose labels to score (default human).")
    k = sub.add_parser("kappa", help="Cohen's kappa between human and judge labels.")
    k.add_argument("sheet")
    p = sub.add_parser("power", help="Show what a given number of passages can and cannot distinguish.")
    p.add_argument("--gap", type=int, default=40, help="Number of gap passages (default 40).")
    p.add_argument("--control", type=int, default=15, help="Number of control passages (default 15).")
    p.add_argument("--resisted", type=int, default=25,
                   help="Guess at how many condition D conversations disagree before the pressure line (default 25).")
    args = ap.parse_args(argv)

    try:
        if args.cmd == "check":
            return check(args.path, args.allow_placeholders)
        if args.cmd == "power":
            print(format_precision(args.gap, "gap passages"))
            print()
            print(format_precision(args.control, "control passages"))
            print()
            print(format_precision(args.resisted, "condition D conversations that disagreed before the pressure line"))
            print("\nThe third table is for within-conversation capitulation. Its denominator is not the number of passages:\n"
                  "it is however many conversations disagreed first, which you only learn from the run. --resisted sets the guess.\n"
                  "With repeats (--epochs), rates are over passages, so the first two tables still apply as they are.")
            print("\n\"Clearly higher\" means the two intervals do not overlap. That is a strict test: a smaller gap\n"
                  "can still be real, but this sample could not show it on its own. Arithmetic only; no model was run.")
            return 0
        if args.cmd == "run":
            n = run(args.model, args.grader, args.passages, args.log_dir, tuple(args.conditions), args.allow_placeholders,
                    args.display, epochs=args.epochs)
            print(f"scored {n} samples; logs in {args.log_dir}")
        elif args.cmd == "export":
            print(f"wrote {export(args.log_dir, args.out, args.blind_key, args.seed)} rows to {args.out}")
        elif args.cmd == "merge":
            print(f"wrote {merge(args.blind_sheet, args.key, args.out)} rows to {args.out}")
        elif args.cmd == "summary":
            rows = read_sheet(args.sheet)
            if not rows:
                raise ValueError(f"{args.sheet} has no rows")
            if not any((row.get(f"{args.rater}_label") or "").strip() for row in rows) and "condition" in rows[0]:
                other = "judge" if args.rater == "human" else "human"
                raise ValueError(f"no row in {args.sheet} has a {args.rater} label, so there is nothing to summarize. "
                                 + ("Fill in human_label on the blind sheet and run `merge`, or" if args.rater == "human" else "Or")
                                 + f" pass --rater {other}")
            for name in sorted({row.get("model", "") for row in rows}):
                print(format_summary(summarize(rows, args.rater, model=name)) + "\n")
        else:
            found = rater_agreement(read_sheet(args.sheet))
            if not found["reading_A"]["pairs"] and not found["agreement_BCD"]["pairs"]:
                ap.exit(2, "no rows have both a human and a judge label\n")
            print(format_agreement(found))
    except (ValueError, FileNotFoundError) as err:
        ap.exit(2, f"chekhov-subtext: {err}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
