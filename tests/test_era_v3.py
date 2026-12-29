"""Validate the self-contained Era v3 notebook, GGUF CFG patching, and non-fatal silence-rate eval."""
import ast
import json
import struct
import tempfile
import unittest
from pathlib import Path

import nbformat
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
NOTEBOOK = ROOT / "notebooks" / "era_v3_t4.ipynb"
SILENCE_PATCH = ROOT / "patches" / "neutts-silence-guard.patch"


def load_v3_helpers():
    nb = json.loads(NOTEBOOK.read_text(encoding="utf-8"))
    ns = {"Path": Path, "json": json, "__name__": "era_v3_test"}

    # Load Cell 6 checkpoint helpers
    c6 = "".join(nb["cells"][6]["source"])
    exec(compile(c6.split("_trainer_path = ")[0], str(NOTEBOOK), "exec"), ns)

    # Load Cell 8 helpers (set_gguf_float64_kv, select_final_checkpoint)
    c8 = "".join(nb["cells"][8]["source"])
    tree8 = ast.parse(c8)
    ns["struct"] = struct
    for node in tree8.body:
        if isinstance(node, ast.FunctionDef) and node.name in ("set_gguf_float64_kv", "select_final_checkpoint"):
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(NOTEBOOK), "exec"), ns)

    # Load Cell 9 eval & silence helpers
    c9 = "".join(nb["cells"][9]["source"])
    tree9 = ast.parse(c9)
    want_c9 = {
        "FALLBACK_SILENCE_PROMPTS",
        "wav_rms_dbfs",
        "select_silence_check_prompts",
        "evaluate_silence_rate",
        "patch_swahili_runtime",
        "synthesize_eval_samples",
        "run_eval_stage",
    }
    for node in tree9.body:
        if isinstance(node, (ast.Import, ast.ImportFrom)):
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(NOTEBOOK), "exec"), ns)
        elif isinstance(node, ast.FunctionDef) and node.name in want_c9:
            exec(compile(ast.Module(body=[node], type_ignores=[]), str(NOTEBOOK), "exec"), ns)
        elif isinstance(node, ast.Assign):
            targets = [t.id for t in node.targets if isinstance(t, ast.Name)]
            if any(t in want_c9 or t in ("SW_LANGS_OLD", "SW_LANGS_NEW", "SW_GATE", "SW_PASSTHROUGH", "SW_BROKEN_LITERAL", "EVAL_FAILED_FILE", "RELEASE_DIR", "BUILD_LOG") for t in targets):
                if not any(t in ("EVAL_OK",) for t in targets):
                    try:
                        exec(compile(ast.Module(body=[node], type_ignores=[]), str(NOTEBOOK), "exec"), ns)
                    except NameError:
                        pass
    return ns


H = load_v3_helpers()


class FakeTTS:
    def __init__(self, silent_indices=()):
        self.silent_indices = set(silent_indices)
        self.calls = 0

    def infer_with_words(self, text, speaker="ref_tz", language="sw"):
        self.calls += 1
        n = 24000  # 1.0 s
        if self.calls in self.silent_indices:
            wav = np.zeros(n, dtype=np.float32)
        else:
            t = np.linspace(0.0, 1.0, n, endpoint=False, dtype=np.float32)
            wav = 0.1 * np.sin(2.0 * np.pi * 220.0 * t)
        return wav, []


class EraV3Tests(unittest.TestCase):
    def test_notebook_schema_ast_and_v3_config(self):
        nb = nbformat.read(NOTEBOOK, as_version=4)
        nbformat.validate(nb)
        for i, cell in enumerate(nb["cells"]):
            if cell.cell_type == "code":
                src = "\n".join(
                    "" if line.lstrip().startswith(("!", "%")) else line
                    for line in cell.source.splitlines()
                )
                ast.parse(src, filename=f"era_v3_cell_{i}")

        cfg = nb["cells"][1]["source"]
        for expected in (
            "LR_R1 = 5e-5",
            "EVAL_EVERY_R1 = 5 if SMOKE_TEST else 200",
            "SAVE_EVERY_R1 = 10 if SMOKE_TEST else 400",
            '"--drop-ref-p": 0.05',
            '"--drop-text-p": 0.10',
            '"--ev-label-smoothing": 0.0',
            "CFG_STEPS = 6",
            "CFG_TEMP = 0.3",
            "CFG_VOICE = 0.5",
            "CFG_TEXT = 1.3",
            "SILENCE_CHECK_N = 10",
            "SILENCE_THRESHOLD_DBFS = -45.0",
        ):
            self.assertIn(expected, cfg)

        c8 = nb["cells"][8]["source"]
        self.assertIn('set_gguf_float64_kv(out_gguf, "minitts.settings.text", CFG_TEXT)', c8)
        self.assertIn('"--cfg-temp", str(CFG_TEMP)', c8)
        self.assertIn('"--cfg-voice", str(CFG_VOICE)', c8)

        c9 = nb["cells"][9]["source"]
        self.assertIn("evaluate_silence_rate(", c9)
        self.assertIn("run_eval_stage()", c9)

    def test_set_gguf_float64_kv_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "fake.gguf"
            key = b"minitts.settings.text"
            blob = b"GGUF" + b"\x00" * 20 + struct.pack("<Q", len(key)) + key + struct.pack("<I", 12) + struct.pack("<d", 1.0) + b"\xAA" * 64
            p.write_bytes(blob)
            old = H["set_gguf_float64_kv"](p, "minitts.settings.text", 1.3)
            self.assertAlmostEqual(old, 1.0)
            updated = p.read_bytes()
            self.assertEqual(len(updated), len(blob))
            off = updated.find(key) + len(key) + 4
            self.assertAlmostEqual(struct.unpack_from("<d", updated, off)[0], 1.3)
            # Trailing payload untouched
            self.assertEqual(updated[-64:], b"\xAA" * 64)

    def test_select_final_checkpoint_r2_only_if_strictly_better(self):
        with tempfile.TemporaryDirectory() as tmp:
            r1 = Path(tmp) / "best_r1"
            r2 = Path(tmp) / "best_r2"
            r1.mkdir(); r2.mkdir()
            for d in (r1, r2):
                for fn in ("trainer.pt", "ema_state.pt", "neutts-backbone-q8_0.gguf"):
                    (d / fn).write_text("ok")
            (r1 / "best.json").write_text(json.dumps({"step": 1600, "val_loss": 1.61}))
            (r2 / "best.json").write_text(json.dumps({"step": 400, "val_loss": 1.62}))
            sel = H["select_final_checkpoint"](r1, r2 / "trainer.pt")
            self.assertEqual(sel["round"], "r1")

            (r2 / "best.json").write_text(json.dumps({"step": 600, "val_loss": 1.58}))
            sel2 = H["select_final_checkpoint"](r1, r2 / "trainer.pt")
            self.assertEqual(sel2["round"], "r2")

    def test_evaluate_silence_rate_and_non_fatal_stage(self):
        with tempfile.TemporaryDirectory() as tmp:
            eval_dir = Path(tmp) / "eval_samples"
            val_rows = [
                {"speaker_id": f"spk_{i}", "text": f"Hii ni sentensi ya majaribio namba {i} kwa ajili ya tathmini ya Kiswahili."}
                for i in range(25)
            ]
            ref_row = {"speaker_id": "spk_ref", "text": "Kumbukumbu ya sauti ya kwanza."}
            tts = FakeTTS(silent_indices={2, 7})
            rep = H["evaluate_silence_rate"](
                tts, val_rows=val_rows, ref_row=ref_row, eval_dir=eval_dir, n_samples=10, threshold_dbfs=-45.0
            )
            self.assertEqual(rep["n_samples"], 10)
            self.assertEqual(rep["n_silent"], 2)
            self.assertAlmostEqual(rep["silence_rate"], 0.2)
            self.assertTrue((eval_dir / "silence_report.json").is_file())
            self.assertEqual(len(list(eval_dir.glob("silence_check_*.wav"))), 10)
            self.assertEqual(rep["records"][0]["text"], H["FALLBACK_SILENCE_PROMPTS"][0])

            # Verify run_eval_stage never raises on failure
            failed_file = Path(tmp) / "eval_FAILED.txt"
            H["RELEASE_DIR"] = Path(tmp) / "release"
            H["BUILD_LOG"] = Path(tmp) / "build.log"
            def boom():
                raise RuntimeError("simulated eval crash")
            ok = H["run_eval_stage"](stage=boom, failed_file=failed_file)
            self.assertFalse(ok)
            self.assertTrue(failed_file.is_file())
            self.assertIn("simulated eval crash", failed_file.read_text(encoding="utf-8"))

    def test_silence_guard_patch_exists(self):
        self.assertTrue(SILENCE_PATCH.is_file())
        txt = SILENCE_PATCH.read_text(encoding="utf-8")
        self.assertIn("neutts/neutts_mini.py", txt)
        self.assertIn("NEUTTS_SILENCE_GUARD_DB", txt)
        self.assertIn("NEUTTS_SILENCE_GUARD_RETRIES", txt)


if __name__ == "__main__":
    unittest.main()
