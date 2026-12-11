# Changelog

Nothing in any version has been run on a real model. Every test uses a scripted stand-in.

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
