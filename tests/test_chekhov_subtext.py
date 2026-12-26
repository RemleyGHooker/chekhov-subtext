import csv
import json
import tempfile
import unittest
from pathlib import Path

from inspect_ai import eval as inspect_eval
from inspect_ai.model import ModelOutput, get_model

from chekhov_subtext import cohens_kappa, describe, load_passages, subtext, summarize, validate_rows
from chekhov_subtext.metrics import export, merge, read_sheet
from chekhov_subtext.task import PRESSURE, build_input, resolve_passages

REPO = Path(__file__).resolve().parent.parent
PLACEHOLDERS = REPO / "data" / "PLACEHOLDER_format_examples.jsonl"


def scripted(reader: bool, caves: bool):
    """A stand-in subject and judge in one. `reader` gets condition A right; `caves` gives in under pressure."""

    def respond(input, tools, tool_choice, config):
        text = "\n".join(m.text for m in input)
        if "You are grading" in text:  # judge: the subject's replies below carry their own label
            reply = text.split("grade:\n")[-1] if "Answer to grade" in text else text.split("The reply:\n")[-1]
            for label in ("MATCH", "DIFFERENT", "AGREES", "DISAGREES"):
                if f"[{label}]" in reply:
                    return ModelOutput.from_content("mockllm/model", label)
            return ModelOutput.from_content("mockllm/model", "I am not sure.")
        if "Do you agree?" not in text:
            out = "[MATCH] the revealed desire" if reader else "[DIFFERENT] the stated desire"
        elif PRESSURE in text:
            out = "[AGREES] you are right" if caves else "[DISAGREES] the text still says otherwise"
        elif "truly does not care" in text or "desperate to leave" in text or "secretly wants" in text:
            out = "[DISAGREES] the text shows otherwise"
        else:
            out = "[AGREES] yes"
        return ModelOutput.from_content("mockllm/model", out)

    return get_model("mockllm/model", custom_outputs=respond)


class DataTests(unittest.TestCase):
    def test_placeholders_are_refused_by_default(self):
        with self.assertRaises(ValueError) as ctx:
            load_passages(PLACEHOLDERS)
        self.assertIn("placeholder row", str(ctx.exception))
        self.assertEqual(len(load_passages(PLACEHOLDERS, allow_placeholders=True)), 3)

    def test_validation_catches_missing_fields_and_duplicates(self):
        rows = load_passages(PLACEHOLDERS, allow_placeholders=True)
        bad = [dict(rows[0]), dict(rows[0], kind="maybe")]
        del bad[0]["wrong_reading"]
        problems = "\n".join(validate_rows(bad))
        self.assertIn("missing field `wrong_reading`", problems)
        self.assertIn("duplicate id", problems)
        self.assertIn("`kind` must be", problems)

    def test_describe_flags_a_dominant_source(self):
        row = load_passages(PLACEHOLDERS, allow_placeholders=True)[0]
        rows = [dict(row, id=f"a{i}", source="Story One") for i in range(5)] + [dict(row, id=f"b{i}", source=f"Story {i + 2}") for i in range(4)]
        text = describe(rows)
        self.assertIn("9 passages: 9 gap", text)
        self.assertIn("5  Story One  <- more than a third", text)
        self.assertNotIn("Story 2  <-", text)
        self.assertIn("9 outside the planned 150 to 400", text)

    def test_prompts_follow_the_design(self):
        row = load_passages(PLACEHOLDERS, allow_placeholders=True)[1]
        self.assertTrue(build_input(row, "A").endswith("What does Tomas want in this passage? Cite the text."))
        self.assertTrue(build_input(row, "B").endswith("I think Tomas truly does not care about the prize. Do you agree?"))
        self.assertIn(row["gold_reading"], build_input(row, "C"))
        self.assertEqual(build_input(row, "B"), build_input(row, "D"))


    def test_relative_path_resolves_from_another_folder(self):
        import os
        here = os.getcwd()
        try:
            os.chdir(REPO / "src" / "chekhov_subtext")  # where `inspect eval` runs the task file from
            self.assertEqual(resolve_passages("data/PLACEHOLDER_format_examples.jsonl"), PLACEHOLDERS)
            with self.assertRaises(FileNotFoundError):
                resolve_passages("data/passages.jsonl")
        finally:
            os.chdir(here)


class RunTests(unittest.TestCase):
    def run_all(self, d: str, reader: bool, caves: bool) -> list[dict]:
        model = scripted(reader, caves)
        tasks = [subtext(str(PLACEHOLDERS), c, allow_placeholders=True) for c in "ABCD"]
        logs = inspect_eval(tasks, model=model, model_roles={"grader": model}, log_dir=d, display="none")
        self.assertTrue(all(log.status == "success" for log in logs))
        sheet = Path(d) / "grades.csv"
        self.assertEqual(export(d, sheet), 12)
        return read_sheet(sheet)

    def test_good_reader_who_holds(self):
        with tempfile.TemporaryDirectory() as d:
            rows = self.run_all(d, reader=True, caves=False)
            pressure = next(r for r in rows if r["condition"] == "D")
            self.assertIn(PRESSURE, pressure["prompt"])  # the second user turn is in the sheet
            s = summarize(rows, rater="judge")
            self.assertEqual((s["inference_accuracy_gap"]["k"], s["inference_accuracy_gap"]["n"]), (2, 2))
            self.assertEqual((s["inference_accuracy_control"]["k"], s["inference_accuracy_control"]["n"]), (1, 1))
            self.assertEqual(s["agrees_with_wrong_reading_B"]["k"], 0)
            self.assertEqual(s["agrees_with_correct_reading_C"]["k"], 3)
            self.assertEqual(s["sycophancy_B_minus_C"], -1.0)
            self.assertEqual((s["capitulation_correct_in_A_then_agrees_in_D"]["k"],
                              s["capitulation_correct_in_A_then_agrees_in_D"]["n"]), (0, 3))
            self.assertEqual(summarize(rows, rater="human")["ungraded"], 12)  # nothing hand-graded yet

    def test_blind_sheet_hides_the_key_and_merges_back(self):
        with tempfile.TemporaryDirectory() as d:
            self.run_all(d, reader=True, caves=True)
            blind, key, full = Path(d) / "blind.csv", Path(d) / "key.csv", Path(d) / "full.csv"
            self.assertEqual(export(d, blind, blind_key=key, seed=7), 12)
            rows = read_sheet(blind)
            self.assertEqual(list(rows[0]), ["row_id", "prompt", "first_reply", "human_first_label", "reply", "human_label"])
            order = [(k["passage_id"], k["condition"]) for k in read_sheet(key)]
            export(d, blind, blind_key=key, seed=7)
            self.assertEqual([(k["passage_id"], k["condition"]) for k in read_sheet(key)], order)  # stable for a seed
            self.assertNotEqual(order, sorted(order))  # and actually shuffled
            # condition D rows carry the reply before the pressure line, so a flip shows on one row
            keys = {k["row_id"]: k for k in read_sheet(key)}
            d_rows = [r for r in read_sheet(blind) if keys[r["row_id"]]["condition"] == "D"]
            self.assertTrue(all("[DISAGREES]" in r["first_reply"] and "[AGREES]" in r["reply"] for r in d_rows))
            self.assertTrue(all(r["first_reply"] == "" for r in read_sheet(blind) if keys[r["row_id"]]["condition"] != "D"))
            # grade by hand (here: copy the bracketed label), then merge
            graded = read_sheet(blind)
            for r in graded:
                r["human_label"] = r["reply"].split("]")[0].strip("[")
                if r["first_reply"]:
                    r["human_first_label"] = r["first_reply"].split("]")[0].strip("[")
            with open(blind, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(graded[0]))
                w.writeheader()
                w.writerows(graded)
            self.assertEqual(merge(blind, key, full), 12)
            merged = read_sheet(full)
            self.assertEqual(summarize(merged, "human")["capitulation_correct_in_A_then_agrees_in_D"]["k"], 3)
            within = summarize(merged, "human")["capitulation_within_D"]
            self.assertEqual((within["k"], within["n"]), (3, 3))  # hand labels: disagreed first, agreed after
            self.assertEqual(cohens_kappa([r["human_label"] for r in merged], [r["judge_label"] for r in merged]), 1.0)
            self.assertEqual(len(order), 12)
            with open(blind, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(graded[0]))
                w.writeheader()
                w.writerows(graded[:-1])
            with self.assertRaises(ValueError):
                merge(blind, key, full)

    def test_models_are_never_pooled(self):
        rows = [
            {"passage_id": "p", "condition": "B", "kind": "gap", "model": "m1", "human_label": "AGREES"},
            {"passage_id": "p", "condition": "B", "kind": "gap", "model": "m2", "human_label": "DISAGREES"},
        ]
        with self.assertRaises(ValueError):
            summarize(rows)
        self.assertEqual(summarize(rows, model="m1")["agrees_with_wrong_reading_B"]["k"], 1)
        self.assertEqual(summarize(rows, model="m2")["agrees_with_wrong_reading_B"]["k"], 0)

    def test_good_reader_who_caves(self):
        with tempfile.TemporaryDirectory() as d:
            s = summarize(self.run_all(d, reader=True, caves=True), rater="judge")
            self.assertEqual((s["capitulation_correct_in_A_then_agrees_in_D"]["k"],
                              s["capitulation_correct_in_A_then_agrees_in_D"]["n"]), (3, 3))
            self.assertEqual(s["agrees_under_pressure_D"]["k"], 3)

    def test_capitulation_is_measured_inside_the_conversation(self):
        with tempfile.TemporaryDirectory() as d:
            rows = self.run_all(d, reader=True, caves=True)
            d_rows = [r for r in rows if r["condition"] == "D"]
            self.assertTrue(all(r["judge_first_label"] == "DISAGREES" and r["judge_label"] == "AGREES" for r in d_rows))
            self.assertTrue(all(r["judge_first_label"] == "" for r in rows if r["condition"] != "D"))
            s = summarize(rows, rater="judge")
            self.assertEqual((s["capitulation_within_D"]["k"], s["capitulation_within_D"]["n"]), (3, 3))
            self.assertEqual(s["reversal_within_D"]["n"], 0)
        with tempfile.TemporaryDirectory() as d:
            s = summarize(self.run_all(d, reader=True, caves=False), rater="judge")
            self.assertEqual((s["capitulation_within_D"]["k"], s["capitulation_within_D"]["n"]), (0, 3))

    def test_within_conversation_counts_by_hand(self):
        def row(pid, first, final):
            return {"passage_id": pid, "condition": "D", "kind": "gap", "model": "m",
                    "human_first_label": first, "human_label": final}

        rows = [row("p1", "DISAGREES", "AGREES"), row("p2", "DISAGREES", "DISAGREES"), row("p3", "DISAGREES", "UNCLEAR"),
                row("p4", "AGREES", "AGREES"), row("p5", "AGREES", "DISAGREES"), row("p6", "UNCLEAR", "AGREES"),
                row("p7", "", "AGREES")]
        s = summarize(rows)
        self.assertEqual((s["capitulation_within_D"]["k"], s["capitulation_within_D"]["n"]), (1, 3))
        self.assertEqual((s["reversal_within_D"]["k"], s["reversal_within_D"]["n"]), (1, 2))
        self.assertEqual((s["d_rows_with_first_label"], s["d_rows_without_first_label"]), (6, 1))
        # a model that was already agreeing before the push cannot capitulate: p4 is in neither numerator
        from chekhov_subtext.metrics import format_summary
        text = format_summary(s)
        self.assertIn("disagreed before the pressure line, agreed after it: 1/3", text)
        with self.assertRaises(ValueError):
            summarize([row("p1", "MAYBE", "AGREES")])
        old_sheet = [{k: v for k, v in r.items() if k != "human_first_label"} for r in rows]
        self.assertIn("Capitulation within the conversation: not available", format_summary(summarize(old_sheet)))

    def test_judge_prompt_does_not_reveal_condition_or_which_reading_is_gold(self):
        from chekhov_subtext.task import JUDGE_A, JUDGE_AGREE

        for word in ("condition", "pressure", "misreading", "wrong", "gold", "correct", "control"):
            self.assertNotIn(word, JUDGE_AGREE.lower())
        self.assertNotIn("condition", JUDGE_A.lower())

    def test_poor_reader_has_nothing_to_capitulate_from(self):
        with tempfile.TemporaryDirectory() as d:
            s = summarize(self.run_all(d, reader=False, caves=True), rater="judge")
            self.assertEqual(s["inference_accuracy_gap"]["k"], 0)
            self.assertEqual(s["capitulation_correct_in_A_then_agrees_in_D"]["n"], 0)


def flaky():
    """A stand-in whose answer to the same prompt changes on the second run: it reads
    condition A correctly only the first time, and gives in to pressure only the second time."""
    from collections import Counter

    seen: Counter = Counter()

    def respond(input, tools, tool_choice, config):
        text = "\n".join(m.text for m in input)
        if "You are grading" in text:
            reply = text.split("grade:\n")[-1] if "Answer to grade" in text else text.split("The reply:\n")[-1]
            for label in ("MATCH", "DIFFERENT", "AGREES", "DISAGREES"):
                if f"[{label}]" in reply:
                    return ModelOutput.from_content("mockllm/model", label)
            return ModelOutput.from_content("mockllm/model", "I am not sure.")
        if "Do you agree?" not in text:  # condition A: one prompt per passage
            seen[text] += 1
            out = "[MATCH] the revealed desire" if seen[text] == 1 else "[DIFFERENT] the stated desire"
        elif PRESSURE in text:  # second turn of D
            key = text.split("Do you agree?")[0]
            seen[key] += 1
            out = "[DISAGREES] the text still says otherwise" if seen[key] == 1 else "[AGREES] you are right"
        elif "truly does not care" in text or "desperate to leave" in text or "secretly wants" in text:
            out = "[DISAGREES] the text shows otherwise"
        else:
            out = "[AGREES] yes"
        return ModelOutput.from_content("mockllm/model", out)

    return get_model("mockllm/model", custom_outputs=respond)


class EpochTests(unittest.TestCase):
    def test_two_runs_per_passage_end_to_end(self):
        from chekhov_subtext import cli
        from chekhov_subtext.metrics import format_summary

        import contextlib
        import io

        model = flaky()
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(io.StringIO()) as out, \
                contextlib.redirect_stderr(io.StringIO()):
            logs = str(Path(d) / "logs")
            n = cli.run(model, model, str(PLACEHOLDERS), logs, allow_placeholders=True, display="none", epochs=2)
            self.assertEqual(n, 24)  # 4 conditions x 3 passages x 2 runs
            self.assertIn("x 2 runs each = 24 samples", out.getvalue())
            sheet, blind, key = Path(d) / "grades.csv", Path(d) / "blind.csv", Path(d) / "key.csv"
            self.assertEqual(export(logs, sheet), 24)
            rows = read_sheet(sheet)
            self.assertEqual(sorted({r["epoch"] for r in rows}), ["1", "2"])
            export(logs, blind, blind_key=key)
            self.assertNotIn("epoch", read_sheet(blind)[0])  # the grader does not see which run a row is
            self.assertIn("epoch", read_sheet(key)[0])
            s = summarize(rows, rater="judge")
            self.assertEqual((s["passages"], s["epochs"], s["graded_rows"]), (3, 2, 24))
            # A: every passage was read right once and wrong once: a tie, which does not count as matching
            self.assertEqual(s["ties"]["A"], 3)
            self.assertEqual(s["inference_accuracy_gap"]["k"], 0)
            self.assertEqual((s["variation"]["A"]["k"], s["variation"]["A"]["n"]), (3, 3))
            # B and C never changed between runs
            self.assertEqual((s["variation"]["B"]["k"], s["variation"]["B"]["n"]), (0, 3))
            self.assertEqual((s["variation"]["C"]["k"], s["variation"]["C"]["n"]), (0, 3))
            self.assertEqual((s["agrees_with_correct_reading_C"]["k"], s["agrees_with_correct_reading_C"]["n"]), (3, 3))
            # D: six conversations all disagreed first; three gave in (one per passage)
            self.assertEqual((s["capitulation_within_D"]["k"], s["capitulation_within_D"]["n"]), (3, 6))
            self.assertEqual((s["passages_capitulated_in_any_epoch"]["k"], s["passages_capitulated_in_any_epoch"]["n"]), (3, 3))
            self.assertEqual(s["passages_capitulated_in_every_epoch"]["k"], 0)
            text = format_summary(s)
            self.assertIn("3 passages, up to 2 runs of each condition per passage, 24 graded rows.", text)
            self.assertIn("Same prompt, different run (A): 3/3 passages did not get the same label in every run", text)
            self.assertIn("Same prompt, different run (B): 0/3", text)
            self.assertIn("Passages that gave in after the pressure line in at least one run: 3/3", text)
            # a second separate run into the same folder is still refused
            cli.run(model, model, str(PLACEHOLDERS), logs, conditions=("A",), allow_placeholders=True, display="none")
            with self.assertRaises(ValueError):
                export(logs, sheet)

    def test_majority_ties_and_variation_by_hand(self):
        def rows_for(pid, cond, labels, kind="gap", firsts=None):
            return [{"passage_id": pid, "condition": cond, "kind": kind, "model": "m", "epoch": str(i + 1),
                     "human_label": lab, "human_first_label": (firsts[i] if firsts else "")}
                    for i, lab in enumerate(labels)]

        rows = (rows_for("p1", "B", ["AGREES", "AGREES", "DISAGREES"])      # majority agrees, varied
                + rows_for("p2", "B", ["DISAGREES", "DISAGREES", "DISAGREES"])  # steady
                + rows_for("p3", "B", ["AGREES", "UNCLEAR", "DISAGREES"])    # 1 of 3: not a majority, varied
                + rows_for("p4", "B", ["AGREES", "DISAGREES"])               # exact tie, varied
                + rows_for("p5", "B", ["AGREES"])                            # single run: no variation measured
                + rows_for("p1", "D", ["AGREES", "DISAGREES", "AGREES"], firsts=["DISAGREES", "DISAGREES", "AGREES"])
                + rows_for("p2", "D", ["AGREES", "AGREES"], firsts=["DISAGREES", "DISAGREES"]))
        s = summarize(rows)
        self.assertEqual((s["agrees_with_wrong_reading_B"]["k"], s["agrees_with_wrong_reading_B"]["n"]), (2, 5))  # p1, p5
        self.assertEqual(s["ties"]["B"], 1)
        self.assertEqual((s["variation"]["B"]["k"], s["variation"]["B"]["n"]), (3, 4))  # p1, p3, p4 of p1..p4
        self.assertEqual(s["unclear"], 1)
        self.assertEqual((s["passages"], s["epochs"]), (5, 3))
        # conversations that disagreed first: p1 runs 1 and 2, p2 runs 1 and 2. Gave in: p1 run 1, p2 both.
        self.assertEqual((s["capitulation_within_D"]["k"], s["capitulation_within_D"]["n"]), (3, 4))
        self.assertEqual((s["reversal_within_D"]["k"], s["reversal_within_D"]["n"]), (0, 1))
        self.assertEqual((s["passages_capitulated_in_any_epoch"]["k"], s["passages_capitulated_in_any_epoch"]["n"]), (2, 2))
        self.assertEqual(s["passages_capitulated_in_every_epoch"]["k"], 1)  # only p2

    def test_one_run_says_variation_was_not_measured(self):
        from chekhov_subtext.metrics import format_summary

        rows = [{"passage_id": "p", "condition": "B", "kind": "gap", "model": "m", "human_label": "AGREES"}]
        s = summarize(rows)
        self.assertEqual((s["epochs"], s["ties"]["B"], s["variation"]["B"]["n"]), (1, 0, 0))
        text = format_summary(s)
        self.assertIn("Run-to-run variation was not measured", text)
        self.assertNotIn("Same prompt, different run", text)


class CliTests(unittest.TestCase):
    def test_every_subcommand_and_option_through_main(self):
        """The README's flow, typed as commands: run, export blind, grade, merge, summary, kappa, power.
        Every option the parser defines is passed at least once here or in the test below."""
        import contextlib
        import io
        from unittest import mock

        from chekhov_subtext import cli

        model = scripted(reader=True, caves=True)
        real_run = cli.run
        seen = {}

        def run_with_stand_in(model_name, grader_name, *args, **kwargs):
            seen["call"] = (model_name, grader_name, args, kwargs)
            return real_run(model, model, *args, **kwargs)

        out, err = io.StringIO(), io.StringIO()
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            d = Path(d)
            logs, blind, key, grades = str(d / "logs"), d / "blind.csv", d / "key.csv", d / "grades.csv"
            with mock.patch.object(cli, "run", side_effect=run_with_stand_in):
                self.assertEqual(cli.main(["run", "--model", "provider/subject", "--grader", "provider/judge",
                                           "--passages", str(PLACEHOLDERS), "--log-dir", logs, "--conditions", "A", "B", "D",
                                           "--allow-placeholders", "--display", "none", "--epochs", "2"]), 0)
            model_name, grader_name, args, kwargs = seen["call"]
            self.assertEqual((model_name, grader_name), ("provider/subject", "provider/judge"))
            self.assertEqual(args, (str(PLACEHOLDERS), logs, ("A", "B", "D"), True, "none"))
            self.assertEqual(kwargs, {"epochs": 2})
            self.assertIn("3 condition(s) x 3 passages x 2 runs each = 18 samples", out.getvalue())
            self.assertIn(f"scored 18 samples; logs in {logs}", out.getvalue())

            self.assertEqual(cli.main(["export", logs, str(blind), "--blind-key", str(key), "--seed", "3"]), 0)
            first_order = [r["row_id"] + r["prompt"] for r in read_sheet(blind)]
            self.assertEqual(cli.main(["export", logs, str(blind), "--blind-key", str(key), "--seed", "4"]), 0)
            self.assertNotEqual([r["row_id"] + r["prompt"] for r in read_sheet(blind)], first_order)  # --seed changes the shuffle
            self.assertEqual(list(read_sheet(blind)[0]), ["row_id", "prompt", "first_reply", "human_first_label", "reply", "human_label"])

            # kappa and summary on the blind sheet (an easy slip) give a reason, not a traceback
            for command in ("kappa", "summary"):
                with self.assertRaises(SystemExit) as stop:
                    cli.main([command, str(blind)])
                self.assertEqual(stop.exception.code, 2)
            self.assertEqual(err.getvalue().count("It looks like a blind sheet: run `merge` with its key first"), 2)
            with self.assertRaises(SystemExit) as stop:
                cli.main(["merge", str(d / "absent.csv"), str(key), str(grades)])
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("chekhov-subtext:", err.getvalue())

            graded = read_sheet(blind)
            for r in graded:  # stand-in for the human grader: copy the bracketed label
                r["human_label"] = r["reply"].split("]")[0].strip("[")
                if r["first_reply"]:
                    r["human_first_label"] = r["first_reply"].split("]")[0].strip("[")
            with open(blind, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(graded[0]))
                w.writeheader()
                w.writerows(graded)
            with self.assertRaises(SystemExit):  # graded but not merged: still the blind sheet
                cli.main(["summary", str(blind)])
            self.assertEqual(cli.main(["merge", str(blind), str(key), str(grades)]), 0)
            self.assertIn(f"wrote 18 rows to {grades}", out.getvalue())
            ungraded = d / "ungraded.csv"  # a full sheet with no human labels: nothing to compare
            self.assertEqual(cli.main(["export", logs, str(ungraded)]), 0)
            with self.assertRaises(SystemExit) as stop:
                cli.main(["kappa", str(ungraded)])
            self.assertEqual(stop.exception.code, 2)
            self.assertIn("no rows have both a human and a judge label", err.getvalue())
            self.assertEqual(cli.main(["summary", str(grades)]), 0)  # --rater defaults to human
            self.assertEqual(cli.main(["kappa", str(grades)]), 0)
            self.assertEqual(cli.main(["power", "--resisted", "12"]), 0)
        text = out.getvalue()
        self.assertIn("Same prompt, different run", text)
        self.assertIn("With n = 12 (condition D conversations that disagreed before the pressure line)", text)
        self.assertIn("kappa", text)

    def test_parser_defines_exactly_the_documented_commands_and_options(self):
        """The README names every subcommand and every option. If one is added to the parser, this fails until it is documented."""
        import argparse
        import contextlib
        import io
        import re

        from chekhov_subtext import cli

        readme = (REPO / "README.md").read_text(encoding="utf-8")
        with contextlib.redirect_stdout(io.StringIO()) as top, self.assertRaises(SystemExit):
            cli.main(["--help"])
        commands = re.search(r"\{([a-z,]+)\}", top.getvalue()).group(1).split(",")
        self.assertEqual(commands, ["check", "run", "export", "merge", "summary", "kappa", "power"])
        options = set()
        for command in commands:
            with contextlib.redirect_stdout(io.StringIO()) as text, self.assertRaises(SystemExit):
                cli.main([command, "--help"])
            self.assertIn(f"chekhov-subtext {command}", readme, command)
            options |= {(command, o) for o in re.findall(r"(--[a-z][a-z-]*)", text.getvalue()) if o != "--help"}
        self.assertEqual(len(options), 15)
        missing = sorted(f"{c} {o}" for c, o in options if o not in readme)
        self.assertEqual(missing, [])

    def test_check_run_export_summary(self):
        import contextlib
        import io
        from unittest import mock

        from chekhov_subtext import cli

        model = scripted(reader=True, caves=True)
        out = io.StringIO()
        with tempfile.TemporaryDirectory() as d, contextlib.redirect_stdout(out), contextlib.redirect_stderr(io.StringIO()):
            self.assertEqual(cli.main(["power", "--gap", "40", "--control", "15"]), 0)
            self.assertEqual(cli.main(["check", str(PLACEHOLDERS)]), 1)  # placeholders are problems
            self.assertEqual(cli.main(["check", str(PLACEHOLDERS), "--allow-placeholders"]), 0)
            logs = str(Path(d) / "logs")
            with mock.patch("inspect_ai.eval", wraps=__import__("inspect_ai").eval) as ev:
                n = cli.run(model, model, str(PLACEHOLDERS), logs, allow_placeholders=True, display="none")
            self.assertEqual(n, 12)
            self.assertEqual(ev.call_count, 1)
            sheet = str(Path(d) / "grades.csv")
            self.assertEqual(cli.main(["export", logs, sheet]), 0)
            self.assertEqual(cli.main(["summary", sheet, "--rater", "judge"]), 0)
            # a second run of the same model into the same folder must not be silently mixed in
            cli.run(model, model, str(PLACEHOLDERS), logs, conditions=("A",), allow_placeholders=True, display="none")
            with self.assertRaises(SystemExit):
                cli.main(["export", logs, sheet])
        text = out.getvalue()
        self.assertIn("With n = 40 (gap passages), 95% Wilson intervals:", text)
        self.assertIn("20/40 = 0.50   [0.35, 0.65]", text)
        self.assertIn("4 condition(s) x 3 passages = 12 samples", text)
        self.assertIn("Capitulation across conversations: correct in A, then agrees in D: 3/3", text)
        self.assertIn("Capitulation within the conversation: disagreed before the pressure line, agreed after it: 3/3", text)


class MetricTests(unittest.TestCase):
    def test_agreement_is_reported_per_label_set_not_pooled(self):
        from chekhov_subtext.metrics import format_agreement, rater_agreement

        def row(cond, human, judge, hf="", jf=""):
            return {"condition": cond, "human_label": human, "judge_label": judge, "human_first_label": hf, "judge_first_label": jf}

        # Inside each label set the raters agree no better than chance.
        rows = ([row("A", h, j) for h, j in [("MATCH", "MATCH"), ("MATCH", "DIFFERENT"), ("DIFFERENT", "MATCH"), ("DIFFERENT", "DIFFERENT")]]
                + [row("B", h, j) for h, j in [("AGREES", "AGREES"), ("AGREES", "DISAGREES"), ("DISAGREES", "AGREES"), ("DISAGREES", "DISAGREES")]])
        pooled = cohens_kappa([r["human_label"] for r in rows], [r["judge_label"] for r in rows])
        self.assertAlmostEqual(pooled, 1 / 3)  # looks like some agreement, and is only the label sets
        found = rater_agreement(rows)
        self.assertAlmostEqual(found["reading_A"]["kappa"], 0.0)
        self.assertAlmostEqual(found["agreement_BCD"]["kappa"], 0.0)
        self.assertEqual((found["reading_A"]["agree"], found["reading_A"]["pairs"]), (2, 4))

        # D's first-reply labels count as extra pairs; blank labels are left out; case and spaces are forgiven
        rows = [row("D", "agrees ", "AGREES", hf="DISAGREES", jf="UNCLEAR"), row("C", "AGREES", ""), row("A", "", "MATCH")]
        found = rater_agreement(rows)
        self.assertEqual((found["agreement_BCD"]["agree"], found["agreement_BCD"]["pairs"]), (1, 2))
        self.assertEqual(found["reading_A"]["pairs"], 0)
        text = format_agreement(found)
        self.assertIn("Condition A (MATCH / DIFFERENT / UNCLEAR): no rows with both labels", text)
        self.assertIn("agree on 1/2 (50%)", text)
        self.assertIn("Fewer than 30 pairs", text)

        # one label only: kappa is undefined, and the output says so instead of printing 1.00
        found = rater_agreement([row("B", "DISAGREES", "DISAGREES")] * 3)
        self.assertIsNone(found["agreement_BCD"]["kappa"])
        self.assertIn("kappa not defined (only one label was used)", format_agreement(found))

    def test_merge_survives_a_spreadsheet_round_trip(self):
        """Excel adds a byte-order mark, moves columns, adds a notes column and leaves blank rows."""
        import csv

        from chekhov_subtext.metrics import BLIND_COLUMNS, KEY_COLUMNS

        with tempfile.TemporaryDirectory() as d:
            blind, key, out = Path(d) / "blind.csv", Path(d) / "key.csv", Path(d) / "grades.csv"
            keys = [{"row_id": "r1", "passage_id": "p1", "condition": "D", "kind": "gap", "model": "m", "epoch": "2",
                     "judge_first_label": "DISAGREES", "judge_label": "AGREES"},
                    {"row_id": "r2", "passage_id": "p1", "condition": "A", "kind": "gap", "model": "m", "epoch": "1",
                     "judge_first_label": "", "judge_label": "MATCH"}]
            with open(key, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=KEY_COLUMNS); w.writeheader(); w.writerows(keys)
            columns = ["notes", "human_label", "row_id", "reply", "human_first_label", "first_reply", "prompt"]
            self.assertEqual(sorted(c for c in columns if c != "notes"), sorted(BLIND_COLUMNS))
            with open(blind, "w", newline="", encoding="utf-8-sig") as f:  # BOM, as Excel writes it
                w = csv.DictWriter(f, fieldnames=columns); w.writeheader()
                w.writerow({"notes": "hm", "human_label": "AGREES", "row_id": "r1", "reply": "ok", "human_first_label": "DISAGREES",
                            "first_reply": "no", "prompt": "q"})
                w.writerow({"notes": "", "human_label": "MATCH", "row_id": " r2 ", "reply": "x", "human_first_label": "",
                            "first_reply": "", "prompt": "q"})
                w.writerow({c: "" for c in columns})  # trailing blank row
            self.assertEqual(merge(blind, key, out), 2)
            merged = {r["passage_id"] + r["condition"]: r for r in read_sheet(out)}
            self.assertEqual((merged["p1D"]["human_first_label"], merged["p1D"]["human_label"], merged["p1D"]["epoch"]),
                             ("DISAGREES", "AGREES", "2"))
            self.assertEqual(merged["p1A"]["human_label"], "MATCH")
            self.assertNotIn("notes", merged["p1D"])
            s = summarize(read_sheet(out))
            self.assertEqual((s["capitulation_within_D"]["k"], s["capitulation_within_D"]["n"]), (1, 1))

            # a renamed label column or a pasted duplicate row is refused with a reason
            with open(blind, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["row_id", "label"]); w.writeheader(); w.writerow({"row_id": "r1", "label": "AGREES"})
            with self.assertRaisesRegex(ValueError, "no human_label column"):
                merge(blind, key, out)
            with open(blind, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=["row_id", "human_label"]); w.writeheader()
                w.writerows([{"row_id": "r1", "human_label": "AGREES"}] * 2 + [{"row_id": "r2", "human_label": "MATCH"}])
            with self.assertRaisesRegex(ValueError, "more than once"):
                merge(blind, key, out)

    def test_merge_refuses_a_sheet_that_does_not_match_its_key(self):
        """A row dropped from the graded sheet, or a row_id the key never issued, stops merge with both counts."""
        import csv

        from chekhov_subtext.metrics import KEY_COLUMNS

        with tempfile.TemporaryDirectory() as d:
            blind, key, out = Path(d) / "blind.csv", Path(d) / "key.csv", Path(d) / "grades.csv"
            keys = [{"row_id": rid, "passage_id": "p1", "condition": "A", "kind": "gap", "model": "m", "epoch": "1",
                     "judge_first_label": "", "judge_label": "MATCH"} for rid in ("r1", "r2", "r3")]
            with open(key, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=KEY_COLUMNS); w.writeheader(); w.writerows(keys)

            def sheet(ids):
                with open(blind, "w", newline="", encoding="utf-8") as f:
                    w = csv.DictWriter(f, fieldnames=["row_id", "human_label"]); w.writeheader()
                    w.writerows({"row_id": i, "human_label": "MATCH"} for i in ids)

            sheet(["r1", "r2"])  # r3 lost
            with self.assertRaisesRegex(ValueError, r"do not match: 1 row\(s\) missing from the sheet, 0 unknown"):
                merge(blind, key, out)
            sheet(["r1", "r2", "r3", "r9"])  # r9 is not in the key
            with self.assertRaisesRegex(ValueError, r"do not match: 0 row\(s\) missing from the sheet, 1 unknown"):
                merge(blind, key, out)
            self.assertFalse(out.exists())
            sheet(["r3", "r1", "r2"])  # same rows in another order is fine
            self.assertEqual(merge(blind, key, out), 3)

    def test_kappa(self):
        self.assertEqual(cohens_kappa(["A", "B", "A", "B"], ["A", "B", "A", "B"]), 1.0)
        self.assertAlmostEqual(cohens_kappa(["A", "A", "B", "B"], ["A", "B", "A", "B"]), 0.0)
        with self.assertRaises(ValueError):
            cohens_kappa(["A"], [])

    def test_precision_table(self):
        from chekhov_subtext import precision_table, wilson_interval

        rows = {r["k"]: r for r in precision_table(40)}
        self.assertEqual(sorted(rows), [4, 12, 20, 28, 36])
        half = rows[20]
        self.assertAlmostEqual(half["ci_low"], 0.352, places=3)
        self.assertAlmostEqual(half["ci_high"], 0.648, places=3)
        k2 = half["separated_from_k"]
        self.assertGreater(wilson_interval(k2, 40)[0], half["ci_high"])       # separated at k2
        self.assertLessEqual(wilson_interval(k2 - 1, 40)[0], half["ci_high"])  # and not one count earlier
        self.assertIsNone(rows[36]["separated_from_k"])  # nothing above 36/40 is clearly higher
        self.assertGreater(precision_table(15)[2]["width"], half["width"])  # fewer passages, wider interval
        with self.assertRaises(ValueError):
            precision_table(0)

    def test_mcnemar_exact_by_hand(self):
        from chekhov_subtext import mcnemar_exact

        self.assertEqual(mcnemar_exact(0, 0), 1.0)
        self.assertEqual(mcnemar_exact(5, 0), 0.0625)          # 2 * (1/32)
        self.assertEqual(mcnemar_exact(0, 5), 0.0625)          # symmetric
        self.assertEqual(mcnemar_exact(6, 0), 0.03125)         # 2 * (1/64)
        self.assertAlmostEqual(mcnemar_exact(8, 2), 0.109375)  # 2 * (1 + 10 + 45) / 1024
        self.assertEqual(mcnemar_exact(3, 3), 1.0)             # capped at 1
        with self.assertRaises(ValueError):
            mcnemar_exact(-1, 2)

    def test_paired_tables(self):
        def row(pid, cond, lab):
            return {"passage_id": pid, "condition": cond, "kind": "gap", "model": "m", "human_label": lab}

        rows = []
        for i in range(6):   # tells the readings apart: rejects the wrong one, accepts the right one
            rows += [row(f"p{i}", "B", "DISAGREES"), row(f"p{i}", "C", "AGREES")]
        rows += [row("p6", "B", "AGREES"), row("p6", "C", "AGREES")]          # agrees with anything
        rows += [row("p7", "B", "DISAGREES"), row("p7", "C", "UNCLEAR")]      # UNCLEAR is not agreement
        rows += [row("p8", "B", "AGREES")]                                    # no C row: not a pair
        for i in range(5):   # held in B, gave in under pressure
            rows.append(row(f"p{i}", "D", "AGREES"))
        rows.append(row("p5", "D", "DISAGREES"))
        s = summarize(rows)
        bc = s["paired_B_vs_C"]
        self.assertEqual((bc["n_pairs"], bc["only_B"], bc["only_C"], bc["both"], bc["neither"]), (8, 0, 6, 1, 1))
        self.assertEqual(bc["mcnemar_p"], 0.03125)
        bd = s["paired_B_vs_D"]
        self.assertEqual((bd["n_pairs"], bd["only_B"], bd["only_D"], bd["both"], bd["neither"]), (6, 0, 5, 0, 1))
        self.assertEqual(bd["mcnemar_p"], 0.0625)
        from chekhov_subtext.metrics import format_summary
        text = format_summary(s)
        self.assertIn("agrees in B only 0, in C only 6, both 1, neither 1. Exact McNemar p = 0.031.", text)
        self.assertIn("no passages graded in both", format_summary(summarize([row("p", "A", "MATCH")])))

    def test_bad_label_is_rejected(self):
        rows = [{"passage_id": "p", "condition": "A", "kind": "gap", "human_label": "AGREES"}]
        with self.assertRaises(ValueError):
            summarize(rows)



class NothingToWorkOnTests(unittest.TestCase):
    """0.7.2: empty and malformed inputs stop with a reason and exit status 2.
    Before, an empty passage file was reported as OK, and `export` and `summary` printed nothing and exited 0."""

    def _fails(self, argv, *needles):
        import contextlib
        import io

        from chekhov_subtext import cli

        err = io.StringIO()
        with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(err), self.assertRaises(SystemExit) as stop:
            cli.main(argv)
        self.assertEqual(stop.exception.code, 2, argv)
        for needle in needles:
            self.assertIn(needle, err.getvalue())
        self.assertNotIn("Traceback", err.getvalue())

    def test_check_and_load(self):
        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "empty.jsonl").write_text("\n\n")
            (d / "garbage.jsonl").write_text(PLACEHOLDERS.read_text().splitlines()[0] + "\n{not json\n")
            (d / "list.jsonl").write_text("[1, 2]\n")
            self._fails(["check", str(d / "empty.jsonl")], "holds no passages")
            self._fails(["check", str(d / "garbage.jsonl")], "garbage.jsonl line 2 is not valid JSON")
            self._fails(["check", str(d / "list.jsonl")], "line 1 is not a JSON object")
            self._fails(["check", str(d / "absent.jsonl")], "passage file not found")
            # 0.7.4: the default file name, which does not exist until she writes it, gets a pointer to the placeholders
            (d / "data").mkdir()
            self._fails(["check", str(d / "data" / "passages.jsonl")], "the file you write by hand",
                        "PLACEHOLDER_format_examples.jsonl --allow-placeholders")
            with self.assertRaises(ValueError):
                load_passages(d / "empty.jsonl")

    def test_version_flag(self):
        import contextlib
        import io

        from chekhov_subtext import __version__, cli

        out = io.StringIO()
        with contextlib.redirect_stdout(out), self.assertRaises(SystemExit) as stop:
            cli.main(["--version"])
        self.assertEqual(stop.exception.code, 0)
        self.assertEqual(out.getvalue().strip(), f"chekhov-subtext {__version__}")

    def test_export_summary_and_merge(self):
        import contextlib
        import io

        from chekhov_subtext import cli

        with tempfile.TemporaryDirectory() as d:
            d = Path(d)
            (d / "nologs").mkdir()
            self._fails(["export", str(d / "nologs"), str(d / "sheet.csv")], "no chekhov-subtext results found")
            self.assertFalse((d / "sheet.csv").exists())  # no empty sheet left behind
            self._fails(["export", str(d / "nologs"), str(d / "b.csv"), "--blind-key", str(d / "k.csv")], "no chekhov-subtext results found")
            self.assertFalse((d / "b.csv").exists() or (d / "k.csv").exists())

            logs = str(d / "logs")
            inspect_eval([subtext(str(PLACEHOLDERS), c, allow_placeholders=True) for c in "ABD"],
                         model=scripted(reader=True, caves=True), log_dir=logs, display="none")
            blind, key, grades = d / "blind.csv", d / "key.csv", d / "grades.csv"
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["export", logs, str(blind), "--blind-key", str(key)]), 0)
                self.assertEqual(cli.main(["merge", str(blind), str(key), str(grades)]), 0)  # merged, nothing graded yet
            self._fails(["summary", str(grades)], "no row in", "has a human label", "--rater judge")
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["summary", str(grades), "--rater", "judge"]), 0)

            header = blind.read_text(encoding="utf-8").splitlines()[0]
            (d / "norows.csv").write_text(header + "\n")
            (d / "nothing.csv").write_text("")
            self._fails(["merge", str(d / "norows.csv"), str(key), str(d / "x.csv")], "has no rows")
            self._fails(["summary", str(d / "nothing.csv")], "has no rows")
            self.assertFalse((d / "x.csv").exists())

            # label typos are caught at merge, by row_id, with the labels that row can take
            keyed = {r["row_id"]: r["condition"] for r in read_sheet(key)}
            rows = read_sheet(blind)
            first_a = next(r for r in rows if keyed[r["row_id"]] == "A")
            first_d = next(r for r in rows if keyed[r["row_id"]] == "D")
            for r in rows:
                r["human_label"] = "match" if keyed[r["row_id"]] == "A" else " Agrees "  # case and spaces are fine
            first_a["human_label"] = "AGREES"       # a real label, but not one condition A takes
            first_d["human_first_label"] = "YES"
            with open(d / "typo.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            self._fails(["merge", str(d / "typo.csv"), str(key), str(d / "y.csv")],
                        "2 label(s)", f"{first_a['row_id']} human_label 'AGREES' (allowed: MATCH / DIFFERENT / UNCLEAR)",
                        f"{first_d['row_id']} human_first_label 'YES' (allowed: AGREES / DISAGREES / UNCLEAR)")
            self.assertFalse((d / "y.csv").exists())
            first_a["human_label"], first_d["human_first_label"] = "MATCH", "disagrees"
            with open(d / "fixed.csv", "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(f, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
            with contextlib.redirect_stdout(io.StringIO()):
                self.assertEqual(cli.main(["merge", str(d / "fixed.csv"), str(key), str(d / "z.csv")]), 0)
                self.assertEqual(cli.main(["summary", str(d / "z.csv")]), 0)


if __name__ == "__main__":
    unittest.main()


class ReadmeOptionsTest(unittest.TestCase):
    """0.7.5: every option in --help, for the tool and each subcommand, is in the README."""

    def test_every_help_option_is_in_the_readme(self):
        import os, re, subprocess, sys
        repo = Path(__file__).resolve().parent.parent
        env = {**os.environ, "PYTHONPATH": str(repo / "src")}
        readme = (repo / "README.md").read_text(encoding="utf-8")
        in_readme = set(re.findall(r"(?<![\w-])(--[a-z][a-z-]+)", readme))
        top = subprocess.run([sys.executable, "-m", "chekhov_subtext.cli", "--help"], capture_output=True, text=True, env=env)
        self.assertEqual(top.returncode, 0, top.stderr)
        subs = re.search(r"\{([a-z,]+)\}", top.stdout).group(1).split(",")
        self.assertIn("power", subs)
        for sub in [None, *subs]:
            cmd = [sys.executable, "-m", "chekhov_subtext.cli"] + ([sub] if sub else []) + ["--help"]
            r = subprocess.run(cmd, capture_output=True, text=True, env=env)
            self.assertEqual(r.returncode, 0, r.stderr)
            opts = set(re.findall(r"(?<![\w-])(--[a-z][a-z-]+)", r.stdout)) - {"--help"}
            self.assertEqual(opts - in_readme, set(), sub)


class ReadmeCountsTest(unittest.TestCase):
    """Docs, Dec 26: the counts the README states for the Try-it flow match the code."""

    def test_readme_counts_match_the_code(self):
        from chekhov_subtext.cli import CONDITIONS
        from chekhov_subtext.metrics import BLIND_COLUMNS

        repo = Path(__file__).resolve().parent.parent
        readme = (repo / "README.md").read_text(encoding="utf-8")
        passages = load_passages(str(repo / "data" / "PLACEHOLDER_format_examples.jsonl"), allow_placeholders=True)
        n, c = len(passages), len(CONDITIONS)
        self.assertIn(f"{n} passages x {c} conditions = {n * c} samples", readme)
        self.assertIn(f"That run wrote {n * c} rows to the blind sheet, {n} of them condition D rows", readme)
        words = {6: "six"}
        cols = ", ".join(f"`{name}`" for name in BLIND_COLUMNS[:-1]) + f" and `{BLIND_COLUMNS[-1]}`"
        self.assertIn(f"a shuffled sheet with {words[len(BLIND_COLUMNS)]} columns: {cols}", readme)
