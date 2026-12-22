"""Only registered test matrices can expire, after both tasks have finished."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from evaluation import evaluate
from scpopflow.utils import MODEL, digest, expire, write


class TestCleanup(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        self.rates = []
        self.keep = []
        self.relative = lambda p: p.relative_to(self.root).as_posix()
        for name in evaluate.TASK_FILES:
            p = self.root / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(b"result")
        locks = {}
        for cohort in ("test78", "only"):
            folder = self.root / cohort
            proto = folder / "protocol.json"
            write(proto, dict(cohort=cohort, arms=[MODEL], files={}))
            files = {}
            for mode in ("rna", "atac"):
                target = folder / MODEL / mode
                target.mkdir(parents=True)
                panel = target / "panel.npy"
                panel.write_bytes(b"keep")
                self.keep.append(panel)
                outputs = {"panel.npy": digest(panel)}
                if cohort == "test78":
                    rate = target / "rates.npy"
                    rate.write_bytes(b"fixture")
                    self.rates.append(rate)
                    outputs["rates.npy"] = digest(rate)
                extra = target / "oracle_rates.npy"
                extra.write_bytes(b"keep")
                self.keep.append(extra)
                path = target / "locked.json"
                write(
                    path,
                    dict(protocol=digest(proto), arm=MODEL, target=mode, files=outputs),
                )
                files[f"{MODEL}/{mode}"] = digest(path)
            lock = folder / "translations.lock.json"
            write(lock, dict(protocol=digest(proto), files=files))
            locks[self.relative(lock)] = digest(lock)
        write(
            self.root / "translation/metric_lock.json",
            dict(translation=locks["test78/translations.lock.json"], files={}),
        )
        write(
            self.root / "immune_age/predictions.lock.json",
            dict(
                translation=locks,
                predictions=digest(self.root / "immune_age/predictions.tsv"),
            ),
        )
        write(
            self.root / "report.lock.json",
            {k: digest(self.root / k) for k in evaluate.TASK_FILES},
        )

    def cleanup(self):
        with patch.object(evaluate, "rel", self.relative):
            return evaluate.cleanup(self.root)

    def test_after_both_tasks(self):
        with patch("runpy.run_path", side_effect=AssertionError("External cleanup")):
            result = self.cleanup()
        self.assertEqual(result["bytes_removed"], 14)
        self.assertFalse(any(p.exists() for p in self.rates))
        self.assertTrue(all(p.read_bytes() == b"keep" for p in self.keep))
        self.assertEqual(result, self.cleanup())

    def test_completed_evaluation_only_verifies(self):
        self.cleanup()
        with (
            patch.object(evaluate, "EVALUATION", self.root),
            patch.object(evaluate, "verify_release") as verify,
            patch.object(evaluate, "cleanup") as cleanup,
            patch.object(evaluate, "infer") as infer,
        ):
            evaluate.main()
            verify.assert_called_once_with()
            cleanup.assert_not_called()
            infer.assert_not_called()

    def test_missing_downstream(self):
        (self.root / "immune_age/summary.tsv").unlink()
        with self.assertRaises(ValueError):
            self.cleanup()
        self.assertTrue(all(p.exists() for p in self.rates))

    def test_changed_results_or_predictions(self):
        for p in [
            self.root / "translation/summary.tsv",
            self.root / "immune_age/predictions.tsv",
            self.keep[0],
            self.rates[-1],
        ]:
            prev = p.read_bytes()
            p.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                self.cleanup()
            self.assertTrue(all(p.exists() for p in self.rates))
            p.write_bytes(prev)

    def test_unregistered_paths(self):
        for name in [
            f"test78/{MODEL}/rna/oracle_rates.npy",
            "../atac/rates.npy",
            "best.pt",
        ]:
            with self.assertRaises(ValueError):
                expire(self.root, {name: "0"}, {"audit": "x"})
        self.assertTrue(all(p.exists() for p in self.rates + self.keep))
