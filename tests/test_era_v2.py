"""Validate the self-contained Era v2 notebook and its checkpoint logic."""
import ast
import json
import os
import sys
import tempfile
import time
import unittest
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "era_v2_t4.ipynb"


def load_helpers():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    cell = next("".join(c["source"]) for c in nb["cells"]
                if c["cell_type"] == "code" and "class BestCheckpointTracker" in "".join(c["source"]))
    ns = {"Path": Path, "__name__": "era_v2_test"}
    helper_code = cell.split("_trainer_path = ")[0]
    exec(compile(helper_code, str(NOTEBOOK), "exec"), ns)

    export = next("".join(c["source"]) for c in nb["cells"]
                  if c["cell_type"] == "code" and "def select_final_checkpoint" in "".join(c["source"]))
    fn = next(n for n in ast.parse(export).body if isinstance(n, ast.FunctionDef) and n.name == "select_final_checkpoint")
    exec(compile(ast.Module(body=[fn], type_ignores=[]), str(NOTEBOOK), "exec"), ns)
    return ns


H = load_helpers()


def save_fake(run, step):
    d = Path(run) / f"step_{step:06d}"
    d.mkdir(parents=True, exist_ok=True)
    for name in ("trainer.pt", "ema_state.pt", "neutts-backbone-q8_0.gguf"):
        (d / name).write_text(f"{name}:{step}")
    return d


def val(step, loss):
    return f"[val step {step:05d}] loss={loss} ev=0.4660 flow=1.3930\n"


class EraV2Tests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.run_dir = self.root / "runs" / "r1"
        self.best = self.root / "best_r1"
        H["REPO_DIR"] = self.root

    def tearDown(self):
        self.tmp.cleanup()

    def feed(self, tracker, step, loss, save=True):
        tracker.observe(val(step, loss))
        if save:
            save_fake(self.run_dir, step)
        tracker.sync()

    def test_notebook_and_python(self):
        nb = nbformat.read(NOTEBOOK, as_version=4)
        nbformat.validate(nb)
        for i, cell in enumerate(nb["cells"]):
            if cell.cell_type == "code":
                source = "\n".join(
                    "" if line.lstrip().startswith(("!", "%")) else line
                    for line in cell.source.splitlines()
                )
                ast.parse(source, filename=f"cell-{i}")
        config = nb["cells"][1]["source"]
        expected = [
            'DATASET_DIR = "/kaggle/input/datasets/edgargulay/tanzanian-swahili-tts-parquet"',
            "ROUND1_STEPS = 30 if SMOKE_TEST else 4000",
            "LR_R1 = 3e-5",
            "SAVE_EVERY_R1 = 10 if SMOKE_TEST else 500",
            "EVAL_EVERY_R1 = 5 if SMOKE_TEST else 250",
        ]
        for item in expected:
            self.assertIn(item, config)
        all_code = "\n".join(c.source for c in nb["cells"] if c.cell_type == "code")
        for item in ('"--no-safetensors"', 'WORK_DIR / "release_sw"', '"sw"', "Auto-detected DATASET_DIR"):
            self.assertIn(item, all_code)

    def test_parser(self):
        p = H["parse_val_line"]
        self.assertEqual(p(val(1500, "1.6259")), (1500, 1.6259))
        self.assertEqual(p("\x1b[32m[val step 00250] loss=1.7e+00 ev=0.4 flow=1.3\x1b[0m"), (250, 1.7))
        for line in (
            "[step 00250/4000] loss=1.2000 ev=0.2 flow=1.0 lr=3.00e-05",
            "$ python -m src.train_minitts",
            "[val step 00250] ev=1.0 lossx=2",
            val(250, "nan"),
            val(250, "inf"),
            val(250, "-inf"),
            "[val step 00250] loss=1.2garbage",
            "",
        ):
            self.assertIsNone(p(line), line)

    def test_pin_and_prune(self):
        self.run_dir.mkdir(parents=True)
        t = H["BestCheckpointTracker"](self.run_dir, self.best, patience=4, keep_last_n=2)
        self.feed(t, 250, "1.7000")
        self.feed(t, 500, "1.6000")
        self.feed(t, 750, "1.6500", save=False)
        self.feed(t, 1000, "1.5000")
        self.assertEqual(t.bad_evals, 0)
        self.feed(t, 1250, "1.5500", save=False)

        # Duplicate lines do not consume patience.
        t.observe(val(1250, "1.5500"))
        t.sync()
        self.assertEqual(t.bad_evals, 1)

        self.feed(t, 1500, "1.5600")
        self.feed(t, 1750, "1.5000", save=False)  # tie is not an improvement
        self.assertFalse(t.stop_requested)
        incomplete = self.run_dir / "step_002250"
        incomplete.mkdir()
        (incomplete / "trainer.pt").write_text("partial")
        self.feed(t, 2000, "1.8000")
        self.assertTrue(t.stop_requested)

        self.assertEqual((t.best_step, t.best_val_loss), (1000, 1.5))
        self.assertEqual((self.best / "trainer.pt").read_text(), "trainer.pt:1000")
        self.assertEqual(json.loads((self.best / "best.json").read_text())["step"], 1000)
        remaining = sorted(d.name for d in self.run_dir.iterdir() if d.is_dir())
        self.assertEqual(remaining, ["step_001500", "step_002000", "step_002250"])
        self.assertFalse((self.root / ".best_r1.tmp").exists())
        self.assertFalse((self.root / ".best_r1.old").exists())

    def test_missing_checkpoint_preserves_previous_best(self):
        t = H["BestCheckpointTracker"](self.run_dir, self.best)
        self.feed(t, 250, "1.7000")
        with self.assertRaises(RuntimeError):
            self.feed(t, 500, "1.6000", save=False)
        self.assertEqual((self.best / "trainer.pt").read_text(), "trainer.pt:250")
        self.assertEqual(t.best_step, 250)

    def test_flags_and_final_selection(self):
        src = 'ap.add_argument("--drop-ref-p")\nap.add_argument("--drop-text-p")'
        got = H["supported_regularization"](src, {
            "--drop-ref-p": 0.1, "--drop-text-p": 0.15, "--ev-label-smoothing": 0.05
        })
        self.assertEqual(got, ["--drop-ref-p", "0.1", "--drop-text-p", "0.15"])

        r1 = save_fake(self.root / "a", 250)
        r2 = save_fake(self.root / "b", 500)
        (r1 / "best.json").write_text(json.dumps({"step": 250, "val_loss": 1.5}))
        (r2 / "best.json").write_text(json.dumps({"step": 500, "val_loss": 1.4}))
        select = H["select_final_checkpoint"]
        self.assertEqual(select(r1, r2 / "trainer.pt")["round"], "r2")
        self.assertEqual(select(r1, None)["round"], "r1")
        (r2 / "best.json").write_text(json.dumps({"step": 500, "val_loss": 1.6}))
        self.assertEqual(select(r1, r2 / "trainer.pt")["round"], "r1")
        with self.assertRaises(RuntimeError):
            H["patch_trainer_source"]("print('different toolkit')")

    def launch(self, script, name="run", best=None, deadline=None):
        path = self.root / f"{name}.py"
        path.write_text(script)
        return H["run_training_with_pruner"](
            [sys.executable, str(path)], self.root / "runs" / name,
            best or self.root / f"best_{name}", keep_last_n=2, patience=4, deadline=deadline,
        )

    def run_fake(self, name, losses, hang=False, deadline=None):
        script = f"""
import sys, time
from pathlib import Path
d = Path({str(self.root / 'runs' / name)!r})
losses = {losses!r}
best = float('inf')
for i, loss in enumerate(losses, 1):
    step = i * 250
    print('[val step %05d] loss=%s ev=0.4000 flow=1.2000' % (step, loss), flush=True)
    value = float(loss)
    improved = value < best
    if improved:
        best = value
    if improved or step % 500 == 0:
        c = d / ('step_%06d' % step)
        c.mkdir(parents=True)
        for name in ('trainer.pt', 'ema_state.pt', 'neutts-backbone-q8_0.gguf'):
            (c / name).write_text(str(step))
    print('[era sync %d]' % step, flush=True)
    if sys.stdin.readline().strip() != 'continue':
        break
""" + ("time.sleep(60)\n" if hang else "")
        return self.launch(script, name=name, deadline=deadline)

    def test_subprocess_early_stop_for_both_rounds(self):
        r1 = self.run_fake("r1", ["1.8", "1.6", "1.4", "1.5", "1.6", "1.7", "1.8", "1.1"])
        r2 = self.run_fake("r2", ["1.3", "1.2", "1.25", "1.3", "1.4", "1.5", "1.0"])
        self.assertEqual(r1, (750, 1.4))
        self.assertEqual(r2, (500, 1.2))
        for name, stop in (("r1", 1750), ("r2", 1500)):
            d = self.root / "runs" / name
            status = json.loads((d / "status.json").read_text())
            self.assertEqual(status["stop_reason"], "early stopping")
            history = json.loads((d / "val_history.json").read_text())
            self.assertEqual(history[-1]["step"], stop)
            self.assertEqual(len(list(d.glob("step_*"))), 2)
        self.assertEqual((self.root / "best_r1" / "trainer.pt").read_text(), "750")
        self.assertEqual((self.root / "best_r2" / "trainer.pt").read_text(), "500")
        with self.assertRaises(RuntimeError):
            self.run_fake("r1", ["1.0"])

    def test_failure_timeout_and_nonfinite(self):
        with self.assertRaisesRegex(RuntimeError, "exit code 3"):
            self.launch("import sys\nsys.exit(3)\n", name="fail")
        result = self.run_fake("timeout", ["1.5"], hang=True, deadline=time.time() + 1.0)
        self.assertEqual(result, (250, 1.5))
        self.assertEqual(json.loads((self.root / "runs/timeout/status.json").read_text())["stop_reason"], "time limit")
        result = self.run_fake("nan", ["1.5", "nan", "1.0"])
        self.assertEqual(result, (250, 1.5))

    @unittest.skipUnless(os.environ.get("ERA_TOOLKIT"), "set ERA_TOOLKIT to check the actual toolkit")
    def test_actual_toolkit_patch(self):
        src = (Path(os.environ["ERA_TOOLKIT"]) / "src/train_minitts.py").read_text()
        patched = H["patch_trainer_source"](src)
        compile(patched, "train_minitts.py", "exec")
        self.assertEqual(H["patch_trainer_source"](patched), patched)
        flags = {"--drop-ref-p": 0.10, "--drop-text-p": 0.15, "--ev-label-smoothing": 0.05}
        self.assertEqual(H["supported_regularization"](patched, flags)[::2], list(flags))


def load_cell9():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    src = "".join(nb["cells"][9]["source"])
    ns = {"Path": Path, "TEMP_DIR": Path("/nonexistent/temp"), "WORK_DIR": Path("/nonexistent") , "RELEASE_DIR": Path("/nonexistent/release_sw")}
    # Define everything except the final execution of the stage.
    exec(compile(src.replace("EVAL_OK = run_eval_stage()", "EVAL_OK = None"), str(NOTEBOOK), "exec"), ns)
    return src, ns


class EraV2EvalStageTests(unittest.TestCase):
    CLEAN_CPP = (
        'bool front_end_has(const std::string & iso) {\n'
        '    static const char * const langs[] = {"en", "fr", "de", "es", "pt", "ko", "it",\n'
        '#ifdef NEUTTS_HAVE_CHINESE\n'
        '                                         "zh",\n'
        '#endif\n'
        '}\n'
        '        if (!front_end_has(iso) || !mtts_engine_supports_language(engine, iso.c_str())) {\n'
        '            if (counted) telemetry::unsupported_language(iso);\n'
        '            return fail(NEUTTS_ERR_UNSUPPORTED_LANGUAGE, "unsupported language: " + std::string(language ? language : ""));\n'
        '        }\n'
        '        if (iso == "ja") {\n'
    )
    GOOD_LITERAL = 'find_first_not_of(" \\t\\r\\n")'
    V1_BROKEN_LITERAL = 'find_first_not_of(" \t\r\n")'

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.src, self.ns = load_cell9()

    def tearDown(self):
        self.tmp.cleanup()

    def read_exact(self, path):
        with open(path, encoding="utf-8", newline="") as f:
            return f.read()

    def check_literal(self, path):
        text = self.read_exact(path)
        line = next(l for l in text.split("\n") if "find_first_not_of" in l)
        # The C++ literal must hold backslash escapes and stay on one line.
        self.assertIn(self.GOOD_LITERAL, line)
        self.assertEqual(line.count('"'), 2)
        self.assertNotIn(self.V1_BROKEN_LITERAL, text)
        self.assertIn('"sw"', text)
        self.assertIn('if (iso == "sw")', text)
        return text

    def test_inline_patch_writes_valid_cpp_literal(self):
        cpp = self.root / "neutts.cpp"
        cpp.write_text(self.CLEAN_CPP)
        self.assertEqual(self.ns["patch_swahili_runtime"](cpp), ["langs[]", "sw passthrough"])
        text = self.check_literal(cpp)
        self.assertEqual(self.ns["patch_swahili_runtime"](cpp), [])
        self.assertEqual(self.check_literal(cpp), text)

    def test_inline_patch_repairs_v1_broken_literal(self):
        cpp = self.root / "neutts.cpp"
        cpp.write_text(self.CLEAN_CPP)
        self.ns["patch_swahili_runtime"](cpp)
        good = self.check_literal(cpp)
        broken = good.replace(self.GOOD_LITERAL, self.V1_BROKEN_LITERAL)
        self.assertNotEqual(broken, good)
        with open(cpp, "w", encoding="utf-8", newline="") as f:
            f.write(broken)
        self.assertIn("repaired broken string literal", self.ns["patch_swahili_runtime"](cpp))
        self.assertEqual(self.check_literal(cpp), good)

    def test_repo_patch_file_is_valid(self):
        patch = (ROOT / "patches" / "neutts-swahili.patch").read_bytes()
        self.assertIn(b'find_first_not_of(" \\t\\r\\n")', patch)
        self.assertNotIn(b"\r", patch)

    def test_eval_failure_is_not_raised_and_is_logged(self):
        failed = self.root / "eval_FAILED.txt"

        def boom():
            raise RuntimeError("Building wheel for neutts failed")

        self.assertFalse(self.ns["run_eval_stage"](boom, failed))
        text = failed.read_text()
        self.assertIn("RuntimeError: Building wheel for neutts failed", text)
        self.assertIn("Traceback", text)

    def test_eval_success_clears_stale_failure_file(self):
        failed = self.root / "eval_FAILED.txt"
        failed.write_text("old")
        self.assertTrue(self.ns["run_eval_stage"](lambda: ["a.wav"], failed))
        self.assertFalse(failed.exists())

    def test_cell9_runs_stage_only_through_wrapper(self):
        self.assertIn("EVAL_OK = run_eval_stage()", self.src)
        self.assertNotIn('"-w", str(WHEELS_DIR), str(NEUTTS_SRC)', self.src)
        self.assertIn("pip wheel (build isolation)", self.src)
        # Release export (cell 8) comes before the eval stage (cell 9).
        nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
        self.assertIn("Best-Checkpoint Q8_0 GGUF Export", "".join(nb["cells"][8]["source"]))

    def test_logged_command_records_failure_output(self):
        log = self.root / "build.log"
        code = self.ns["run_logged"]([sys.executable, "-c", "import sys; print('cmake error here'); sys.exit(3)"], log)
        self.assertEqual(code, 3)
        self.assertIn("cmake error here", log.read_text())


if __name__ == "__main__":
    unittest.main()
