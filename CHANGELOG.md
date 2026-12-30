# Changelog

Nothing in any version has been run on a real model. Every test uses a scripted stand-in.

## Tests, 2026-12-29
- New test: the README's sentence about the evallint CI job matches `.github/workflows/evallint.yml`: the workflow is named, evallint is installed from a pinned commit, and the job runs `evallint .` with `--strict`. Checked by removing `--strict` from the workflow and, separately, unpinning the install; each made it fail.

## Docs, 2026-12-28
- README fixes diagram: the 0.7.5 box (help text on every option, README lists them all) pointed only at `check`, though the change covers every command. Its arrows now go to all five steps. Both README diagrams were rendered and checked against the code: commands, the Python 3.11 floor and 3.11 to 3.13 test matrix, Wilson 95% intervals in summary, and kappa kept per label set all match.

## Tests, 2026-12-26
- New test: the counts the README states for the Try-it flow match the code: 3 passages x 4 conditions = 12 samples, 12 blind rows with 3 condition D rows, and the six blind columns in order. All matched; a stand-in run from a fresh clone wrote 12 rows, 3 with `first_reply`, in those columns. Checked that changing any of the three in the README makes the test fail. No code changed.

## CI, 2026-12-25
- New workflow `evallint.yml`: runs evallint 0.8.8 (pinned to commit eb3a5cf) with `--strict` on every push and pull request. Run the same way here first: 0 errors, 0 warnings, 0 notes. README Develop section says so.

## Docs, 2026-12-24
- README Try-it section: says only `run` calls a model, and the other commands work with no key and no network. Checked from a fresh clone of 60cc121 with the network blocked: check, export, merge, summary and kappa exited 0 on the placeholder rows (logs from a stand-in run, labels filled by script); `run` with a real model string exited 1.

## Docs, 2026-12-23
- README Develop section: says the tests need no API key but do need the network once, for the tokenizer file Inspect fetches on first use. Checked from a fresh clone of 2c1d3d1 with no keys set: blocked network and no cached file, 9 of 31 fail; file available, all 31 pass.

## Tests, 2026-12-23
- New test: `merge` refuses a graded sheet that lost a row or gained an unknown `row_id`, and accepts the same rows in another order. This behavior existed and was untested; no code changed. README names the tests behind its merge promises.

## Docs, 2026-12-20
- README: the Try-it commands were rerun from a fresh clone of 0.7.5 (stand-in model for run, labels filled by script): 12 samples, 12 blind rows, 3 with first_reply, and kappa printed one line per label set, as the README says. It now records the Dec 20 run.
- README picture of the two grading sheets: the merged-sheet panel now says it shows 5 of grades.csv's 12 columns. Regenerated with docs/img/make_figures.py; the conditions picture came out unchanged.

## Docs, 2026-12-19
- README: the fixes diagram runs top to bottom, so only one arrow still grazes a box (the 0.7.2 empty-file note passes the edge of the 0.7.3 box), and the 0.7.5 help-text note points at the first command instead of `run`. Checked by rendering with mermaid-cli.

## 0.7.5 (2026-12-18)
- `--help` now describes every option and gives its default: `check --allow-placeholders`, `run --passages`, `--log-dir` (default `logs`), `--conditions`, `--display`, `export --seed`, `summary --rater`. Nothing else in the code changed.
- README: the options table gains `run --log-dir` and `--epochs`, `summary --rater` and the three `power` options, and a line on `--version`.
- New test: every option printed by `chekhov-subtext --help` and each subcommand's `--help` appears in the README.
- README: a "Fixed recently" row and a node in its diagram.

## Docs, 2026-12-15 (no code change, version stays 0.7.4)
- The "Try it in two minutes" section was followed again from a fresh clone on 0.7.4, with a scripted stand-in model for `run` and labels filled in by a script: check, run, export (12 rows), merge, summary, kappa, and `check data/passages.jsonl` stopping with the hand-written-file message. All matched.
- README: a diagram under "Fixed recently" showing which step of the flow each fix from 0.7.2 to 0.7.4 sits on.

## 0.7.4 (2026-12-13)
- The labeling guide's steps were followed from a fresh `git clone` in an empty folder, with a scripted stand-in model and the invented placeholder rows. Every step matched except the first: `check data/passages.jsonl` failed with only "not found", which on a fresh clone is expected (the file is written by hand) but did not say so. It now says it is the hand-written file and gives the command for the placeholder rows.
- `chekhov-subtext --version`.
- README: a "Try it in two minutes on placeholder rows" section, every command of which was run; a picture of the blind sheet and the merged sheet, drawn from files the tool wrote in that run (saved in `docs/img/sheets/`, no Chekhov text); a "Fixed recently" table.

## 0.7.3 (2026-12-13)
- Requires Python 3.11 or newer, for the same reason as ctxsqueeze 0.12.2: on Python 3.10 the Inspect release that pip installs fails at import. Seen on GitHub's test runner for ctxsqueeze; this package has the same dependency and was not tested on 3.10 separately.
- README: a picture of the four conditions and a diagram of the flow from passage file to summary.
- Tests now run on GitHub on every push (Python 3.11 to 3.13).

## 0.7.2 (2026-12-12)
- All 7 subcommands and all 15 options in the README were run from a clean install on the three invented placeholder rows with a scripted stand-in: check, run (plain, `--conditions B D`, `--epochs 3`, no `--grader`), export (full and blind, `--seed`), merge, summary (both raters), kappa, power. Column names, messages and the documented refusals (blind sheet given to summary or kappa, a second run in one log folder, a renamed column) matched the README. Five inputs with nothing in them were handled badly and are fixed.
- Fix: `check` on an empty passage file printed "OK: every row has every field" and exited 0. It is now an error. A line that is not valid JSON is reported with the file name and line number.
- Fix: `export` on a log folder with no results wrote a header-only sheet and exited 0. It now stops, and writes nothing.
- Fix: `summary` on a sheet with no rows printed nothing and exited 0, and on a sheet where the chosen rater has no labels it printed a page of "no graded rows". Both now stop with one line saying what is missing.
- Fix: `merge` on a sheet with no rows said only that the sheet and key do not match. It now says the sheet has no rows.
- New: `merge` checks every label against the labels its row can take and lists the bad ones by `row_id`. Before, a typo passed through `merge` and was caught by `summary`, which could only name the passage id and condition, and the blind sheet shows neither. Letter case and surrounding spaces are still accepted.
- README: the above, and the three exit statuses.

## 0.7.1 (2026-12-10)
- Fix: `kappa` or `summary` given the blind sheet (an easy slip, since it is the file you just graded) stopped with a Python traceback. They now stop with a sentence saying to run `merge` first. Found by typing the README's flow through the command line in a test.
- README: six options the command line had and the README never named are now in a table (`--allow-placeholders` on `check` and `run`; `--passages`, `--conditions` and `--display` on `run`; `--seed` on `export`), and the blind sheet's six columns are listed by name.
- Tests: one test runs every subcommand through the command line, passing each of its 15 options at least once between it and the existing one. Another fails if a subcommand or option is added without a README entry.
- This changelog, written from the commit history.

## 0.7.0 (2026-12-09)
- Rater agreement is reported per label set (condition A; conditions B, C and D), not pooled. A pooled kappa is inflated.
- `merge` accepts a sheet that has been through a spreadsheet, and refuses a renamed label column or a duplicated row.
- `power --resisted` adds a third table for the capitulation denominator.

## 0.6.0 (2026-12-09)
- `run --epochs N` repeats every passage. Rates are computed over passages by majority, ties are counted, and each condition reports how many passages changed label between runs.

## 0.5.0 (2026-12-08)
- Capitulation is measured inside the condition D conversation: the judge grades the reply before the pressure line as well as the final one, and the sheets have a column for the human to do the same.

## 0.4.1 (2026-12-06)
- README marks the dataset file as not yet built.

## 0.4.0 (2026-12-06)
- Paired tables and an exact McNemar test in the summary.

## 0.3.0 (2026-12-06)
- `power`: what a given number of passages can and cannot distinguish.

## 0.2.1 (2026-12-06)
- One `chekhov-subtext` command for check, run, export, merge, summary and kappa.

## 0.2.0 (2026-12-05)
- Blind grading sheet, per-model summaries, and a check of the passage file.

## 0.1.0 (2026-12-05)
- Scaffold: one Inspect task with four prompt conditions, a loader, and metrics.
