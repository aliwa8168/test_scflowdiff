"""Small offline checks for the training boundary and the two final tasks."""

import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import call, patch

import numpy as np
import pandas as pd
import torch
from evaluation import immune_age, translation
from scipy import sparse
from scpopflow.data import Data, profile_scale, training_keys
from scpopflow.statistics import _halves, group_profiles
from scpopflow.models import EcoFlow, SharedQuantitativeAE
from scpopflow.prepare import normalize_sex
from scpopflow.train import validation_score
from scpopflow.utils import AE_PLAN, MODEL, StepPlan

from scpopflow import __main__ as cli
from scpopflow import train, utils


class TestRuns(unittest.TestCase):
    def test_clean_checkout_and_shared_backbone(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            base = root / "experiments/cima"
            current = root / "experiments/cima_gshift_rep016"
            self.assertEqual(utils.DEFAULTS["dataset"], "cima")
            self.assertEqual(utils.run_paths(root, "cima"), (base, base))
            (root / "experiments").mkdir()
            utils.write(root / "experiments/active.json",
                        {"cima": {"backbone": base.name, "run": current.name}})
            self.assertEqual(utils.run_paths(root, "cima"), (base, current))
            self.assertEqual(utils.run_paths(root, "cima", decoder="repeat"),
                             (base, base / "decoders/repeat"))
            fresh = root / "experiments/cima_repeat"
            self.assertEqual(utils.run_paths(root, "cima", "repeat"), (fresh, fresh))
            rerun = utils.run_paths(root, "cima", "repeat", "ablation")
            self.assertEqual(rerun, (fresh, fresh / "decoders/ablation"))

    def test_launch_records_inputs_and_preserves_original(self):
        with tempfile.TemporaryDirectory() as tmp:
            # Use project-relative paths in production, isolate the fixture's path mapping.
            with (patch.object(utils, "WORK", Path(tmp)),
                  patch.object(utils, "rel", side_effect=lambda p: p.name)):
                cli.record_launch(["scpopflow.prepare"])
                path = Path(tmp) / "launch.json"
                saved = utils.read(path)
                self.assertEqual(saved["config"], utils.DEFAULTS)
                self.assertEqual(saved["config_sha256"], utils.digest(utils.CONFIG))
                self.assertIn("flow.py", saved["source"])
                cli.record_launch(["evaluation.evaluate"])
                self.assertEqual(utils.read(path), saved)

    def test_openproblem_and_run_names(self):
        root = Path("checkout")
        op = root / "experiments/openproblem"
        self.assertEqual(utils.run_paths(root, "openproblem"), (op, op))
        for invalid in ("../x", "x/y", "x\\y", ""):
            with self.assertRaises(ValueError):
                utils.run_paths(root, "cima", invalid)

    def test_default_matches_registered_experiment_a(self):
        self.assertEqual(utils.DEFAULTS["gshift_dim"], 32)
        self.assertEqual(utils.DEFAULTS["agop"], "auto")
        protocol = utils.PROJECT / "experiments/cima_gshift_rep016/runs/training/protocol.json"
        if protocol.is_file():
            spec = utils.read(protocol)
            self.assertEqual(spec["rfm_context"], "gshift")
            self.assertEqual(spec["coefficients"], utils.DEFAULTS["coefficients"])
            self.assertTrue(spec["agop"])
            self.assertEqual(spec["gshift_dim"], 32)

    def test_resume_cleanup_does_not_restart_training(self):
        with tempfile.TemporaryDirectory() as tmp:
            results = Path(tmp)
            (results / "report.lock.json").touch()
            self.assertEqual(cli.plan("run", results, False), ["evaluation.evaluate", "verify"])
            utils.write(results / "rates_cleanup.json", {"state": "complete"})
            self.assertEqual(cli.plan("run", results, False), ["verify"])

    def test_dry_run_has_no_side_effects(self):
        with (
            patch.object(sys, "argv", ["scpopflow", "run", "--dry-run"]),
            patch.object(utils, "RESULTS", Path("empty-fixture")),
            patch.object(cli, "module") as launch,
            patch.object(utils, "verify_release") as verify,
            patch.object(cli, "record_launch") as record,
        ):
            cli.main()
            record.assert_not_called()
            launch.assert_not_called()
            verify.assert_not_called()


class TestTraining(unittest.TestCase):
    def setUp(self):
        launch = patch.object(cli, "record_launch")
        launch.start()
        self.addCleanup(launch.stop)

    def test_fixed_budgets(self):
        plans = [AE_PLAN, Data.flow_plan(), Data.decoder_plan()]
        for plan, interval, warmup in zip(plans, (5000, 2500, 1500), (500, 500, 300)):
            self.assertEqual(
                (plan.max_steps, plan.interval, plan.warmup), (30000, interval, warmup)
            )
            self.assertAlmostEqual(plan.lr(1, 1, 0.1), 1 / warmup)
            self.assertEqual(plan.lr(warmup, 1, 0.1), 1)
            self.assertEqual(plan.lr(30000, 1, 0.1), 0.1)
            history = []
            for step in plan.steps(0, history):
                if step % interval == 0:
                    plan.observe(history, {"step": step, plan.metric: 1})
            self.assertEqual(plan.selection(history), dict(step=interval, steps_run=30000))

    def test_resume(self):
        plan = StepPlan(2, 1, max_steps=6)
        history = [dict(step=2, score=1.0)]
        with self.assertRaises(ValueError):
            list(plan.steps(3, history))
        for step in plan.steps(2, history):
            if step % 2 == 0:
                plan.observe(history, dict(step=step, score=0.5))
        self.assertEqual(plan.selection(history), dict(step=4, steps_run=6))

    def test_split_sampling(self):
        def fixture(train_n, valid_n):
            db = Data.__new__(Data)
            db.train = np.array([True, False])
            db.sizes = np.array([[train_n], [valid_n]])
            db.n = torch.from_numpy(db.sizes)
            db.init_sampling()
            db.offsets = torch.tensor([0, train_n])
            db.N = train_n + valid_n
            db.sorted_cells = torch.arange(db.N)
            return db

        def draw(db, validation=False):
            idx = torch.tensor([int(validation)])
            generator = torch.Generator().manual_seed(11)
            picked = db.draw_cells(idx, db.n[idx, 0], 64, generator, validation=validation)
            return picked.flatten(), generator.get_state()

        small = fixture(80, 17)
        large = fixture(80, 301)
        first, g1 = draw(small)
        second, g2 = draw(large)
        self.assertTrue(torch.equal(first, second) and torch.equal(g1, g2))
        self.assertEqual(len(first.unique()), 64)
        self.assertTrue((first < 80).all())
        validation, _ = draw(large, True)
        self.assertTrue((validation >= 80).all())
        self.assertGreater(int(validation.max()), 80 + 80)
        tiny = fixture(3, 2)
        ids, _ = draw(tiny)
        self.assertEqual(sorted(ids[:3].tolist()), [0, 1, 2])
        self.assertTrue((ids[3:] == 0).all())

    def test_sex_normalization(self):
        np.testing.assert_array_equal(
            normalize_sex([" f ", "F", "Female", "fEMALE", "M", "m", " MALE "]),
            ["female"] * 4 + ["male"] * 3,
        )
        for labels in ([""], ["other"], ["unknown"], [None]):
            with self.assertRaises(ValueError):
                normalize_sex(labels)

    @torch.inference_mode()
    def test_custom_dimensions(self):
        widths = (11, 17)
        ae = SharedQuantitativeAE(widths).eval()
        for mode, width in enumerate(widths):
            counts = torch.ones((2, width))
            depth = torch.full((2,), 100.0)
            self.assertTrue(torch.isfinite(ae(mode, counts, depth)))
            self.assertEqual(ae.encode(mode, counts, depth).shape, (2, 512))
        flow = EcoFlow(3).eval()
        mode = torch.tensor([0, 1])
        features = (
            torch.zeros(2, 3, 512),
            torch.ones(2, 3, 2),
            torch.ones(2, 3, dtype=torch.bool),
            mode,
            torch.eye(2),
        )
        pred = flow(
            features,
            torch.zeros(2, 16, 32),
            torch.zeros(2),
            torch.tensor([0, 2]),
            mode,
            torch.ones(2, 3),
            torch.arange(2),
        )
        self.assertEqual(pred.shape, (2, 16, 32))
        self.assertTrue(torch.isfinite(pred).all())

    def test_completed_translation_never_trains(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch.object(utils, "RESULTS", Path(folder)),
            patch.object(cli, "module") as run,
            patch("scpopflow.utils.verify_release") as verify,
            patch.object(sys, "argv", ["scpopflow", "run"]),
        ):
            (Path(folder) / "translation.lock.json").touch()
            cli.main()
            run.assert_not_called()
            verify.assert_called_once()

    def test_training_includes_evaluation_after_lock(self):
        for entry in ([], ["run"], ["train"]):
            with (
                self.subTest(entry=entry),
                patch.object(cli, "module") as launch,
                patch("scpopflow.utils.verify_release") as verify,
                patch.object(utils, "RESULTS", Path("empty-fixture")),
                patch.object(utils, "REUSE_BACKBONE", False),
                patch.object(sys, "argv", ["scpopflow", *entry]),
            ):
                cli.main()
                phases = [
                    call("scpopflow." + p) for p in ("prepare", "autoencoder", "flow", "train")
                ]
                self.assertEqual(launch.call_args_list, phases + [call("evaluation.evaluate")])
                verify.assert_called_once_with()

    def test_training_failure_cannot_start_evaluation(self):
        with (
            patch.object(
                cli, "module", side_effect=[None, None, None, RuntimeError("failed")]
            ) as launch,
            patch.object(utils, "RESULTS", Path("empty-fixture")),
            patch.object(utils, "REUSE_BACKBONE", False),
            patch.object(sys, "argv", ["scpopflow"]),
        ):
            with self.assertRaises(RuntimeError):
                cli.main()
            self.assertNotIn(call("evaluation.evaluate"), launch.call_args_list)

    def test_decoder_only_skips_backbone_training(self):
        with (
            patch.dict("os.environ"),
            patch.object(utils, "REUSE_BACKBONE", True),
            patch.object(utils, "RESULTS", Path("empty-fixture")),
            patch.object(cli, "module") as launch,
            patch("scpopflow.utils.verify_release") as verify,
            patch.object(sys, "argv", ["scpopflow", "run", "--decoder-run", "repeat"]),
        ):
            cli.main()
            self.assertEqual(launch.call_args_list, [call("scpopflow.train"), call("evaluation.evaluate")])
            verify.assert_called_once_with()

    def test_training_only_keys(self):
        db = SimpleNamespace(
            train=np.array([True, False, True]),
            S=21,
            d=np.array([0, 1, 2, 2]),
            s=np.array([8, 4, 2, 1]),
        )
        np.testing.assert_array_equal(training_keys(db, [0, 2, 3]), [8, 23, 22])
        with self.assertRaises(ValueError):
            training_keys(db, [0, 1])

    def test_lock_keeps_earliest_best_and_never_exports_dev_cells(self):
        heads = torch.nn.ModuleList([torch.nn.Module(), torch.nn.Module()])
        for head in heads:
            head.register_buffer("state_shift", torch.zeros(1))

        def update(mode, step):
            heads[mode].state_shift.fill_(step)
            return {"loss": torch.tensor(1.0)}

        def validate(model, step, *, check=False):
            steps = dict(zip(("rna", "atac"), (int(h.state_shift.item()) for h in model)))
            if check:
                self.assertEqual(step, {"rna": 2, "atac": 3})
                self.assertEqual(steps, step)
            else:
                self.assertEqual(steps, {"rna": step, "atac": step})
            val = {"rna": float(steps["rna"] != 2), "atac": float(steps["atac"] < 3)}
            return {"step": step, "validation": val, "score": sum(val.values()) / 2}

        fit = SimpleNamespace(avg=heads, update=update, state=dict)
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.multiple(train, ARM=Path(tmp), WEIGHTS=Path(tmp)),
            patch.object(train, "Fit", return_value=fit),
            patch.object(train, "status"),
            patch.object(torch.cuda, "max_memory_allocated", return_value=0),
        ):
            (Path(tmp) / "ae.pt").write_bytes(b"fixture")
            train.train(
                SimpleNamespace(
                    db=SimpleNamespace(
                        meta={"id": "fixture"},
                        decoder_plan=lambda: StepPlan(1, 1, max_steps=4),
                    )
                ),
                validate,
                None,
                "fixture",
            )
            lock = train.read(Path(tmp) / "locked.json")
            self.assertEqual(lock["step"], {"rna": 2, "atac": 3})
            self.assertEqual(lock["score"], 0.)
            self.assertEqual(lock["validation"], {"rna": 0., "atac": 0.})
            self.assertEqual(lock["steps_run"], 4)
            self.assertEqual(set(lock["files"]), {"decoder.pt"})
            self.assertFalse(list(Path(tmp).rglob("*.npy")))

    def test_validation_score(self):
        rng = np.random.default_rng(42)
        raw = rng.random((3, 21, 5))
        db = SimpleNamespace(raw=[raw, raw], val=np.arange(3), counts=np.full((3, 21), 20))
        rep = {"basis": rng.normal(size=(21, 5, 2)), "weight": np.ones((21, 2))}
        for m in [0, 1]:
            self.assertAlmostEqual(validation_score(db, rep, raw, m), 0)
            self.assertGreater(validation_score(db, rep, raw + 0.2, m), 0)


class TestTasks(unittest.TestCase):
    def test_training_targets_and_halves_share_cell_weights(self):
        x = sparse.csr_matrix([[1, 0], [0, 1]] * 2 + [[0, 1], [1, 0]] * 2)
        d = np.array([10, 100, 10, 100, 10, 100, 10, 100], dtype=float)
        chunks = [np.arange(4), np.arange(4, 8)]
        keys = np.repeat([0, 1], 4)
        n = np.array([[4], [4]])
        for binary in (False, True):
            rates = x.toarray() if binary else x.toarray() / d[:, None]
            expected = rates.reshape(2, 4, 2).mean(1)
            if not binary:
                expected = np.log1p(1e6 * expected)
            result = group_profiles(x, d, keys, n, "atac", binary=binary)
            np.testing.assert_allclose(result[:, 0], expected)
            halves = _halves((x, np.arange(8), d), chunks, 1,
                             np.random.default_rng(19), 1, binary=binary)
            rng = np.random.default_rng(19)
            ids = np.stack([rng.permutation(c).reshape(2, 2) for c in chunks], axis=1)
            ref = rates[ids].mean(2)
            if not binary:
                ref = np.log1p(1e6 * ref)
                ref -= ref.mean(2, keepdims=True)
            ref -= ref.mean(1, keepdims=True)
            np.testing.assert_allclose(halves[0], ref, atol=1e-7)

    def test_profile_scale_excludes_validation(self):
        raw = np.array([1., 3., 500.]).reshape(3, 1, 1)
        train = np.array([True, True, False])
        scale = profile_scale(raw, np.full((3, 1), 25), train)
        np.testing.assert_allclose(scale, [[np.sqrt(2)]])

    def test_clock_coverage_uses_feature_names(self):
        pred = pd.DataFrame({"Missing__ATAC__state_X": [1, 0]})
        real = pd.DataFrame({"Missing__state_X": [1, 0]})
        immune_age.check_missing_flags(pred, real, "atac")
        real.loc[0, "Missing__state_X"] = 0
        with self.assertRaises(AssertionError):
            immune_age.check_missing_flags(pred, real, "atac")

    def test_translation(self):
        x = torch.randn(90, 5, generator=torch.Generator().manual_seed(123))
        self.assertAlmostEqual(
            translation.mmd(x, x, translation.bandwidth(x, x), block=32), 0, places=5
        )
        self.assertAlmostEqual(translation.frechet(x.numpy(), x.numpy()), 0, places=7)
        med, _ = translation.ilisi(x.numpy(), (x + 0.01).numpy())
        self.assertTrue(0 <= med <= 1)
        n = np.array([[12, 20], [20, 50]])
        a = np.arange(16.0).reshape(2, 2, 4)
        b = a.copy()
        b[0, 0] = np.nan
        np.testing.assert_allclose(translation.profile_pcc(a, b, n), [1, 1])

    def test_age(self):
        x = pd.DataFrame(
            {
                "source": ["rna"] * 2,
                "cohort": ["only"] * 2,
                "sex": ["female", "male"],
                "age": [20, 40],
                "Unimodal": [20.0, 39.0],
                "Median": [22.0, 45.0],
                MODEL: [22.0, 36.0],
            }
        )
        summary = immune_age.summarize(x)
        self.assertNotIn("RealFusion", summary.method.tolist())
        r = summary[(summary.method == MODEL) & (summary.sex == "all")].iloc[0]
        self.assertAlmostEqual(r.mae, 3.0)
        self.assertAlmostEqual(r.rmse, np.sqrt(10.0))
        self.assertAlmostEqual(r.pearson_r, 1.0)
        x["GeneratedTarget"] = [21., 41.]
        x["RealTarget"] = [np.nan, np.nan]
        external = immune_age.summarize(x)
        self.assertNotIn("RealTarget", external.method.tolist())
        x["cohort"] = "test78"
        x["RealTarget"] = x["age"]
        x["RealFusion"] = x["age"]
        paired = immune_age.summarize(x)
        maes = paired[paired.sex == "all"].set_index("method").mae
        self.assertEqual(maes["GeneratedTarget"], 1.)
        self.assertEqual(maes["RealTarget"], 0.)

    def test_atac_rates_equal_cell_weight(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.object(translation, "IN", Path(tmp)),
        ):
            x = sparse.csr_matrix([[1, 0], [0, 1]])
            sparse.save_npz(Path(tmp) / "atac.npz", x)
            np.save(Path(tmp) / "atac_depth.npy", np.array([100, 1000]))
            v = translation.raw_panel("atac", np.array([0, 0]), np.array([[2]]))
            np.testing.assert_allclose(v[0, 0], np.log1p([5000, 500]))
