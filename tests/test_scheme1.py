from pathlib import Path
from tempfile import TemporaryDirectory
import json
import unittest

import h5py
import numpy as np
import pandas as pd
from scipy.stats import nbinom
import torch

from scflowdiff.core.quantitative import QuantitativeAE, expected_nb_log1p
from scflowdiff.core.scheme1_data import (
    MODALITIES,
    PACK_VERSION,
    PackedCima,
    _store_modality,
    _training_targets,
)
from scflowdiff.downstream.immune_age.scheme1 import validate
from scflowdiff.training.scheme1 import (
    DonorContext,
    Settings,
    TranslationRun,
    make_flow,
    train_ae,
    train_flow,
)


def _fixture(path, cells=4):
    donors = [
        {"id": f"{sex}-{index}", "sex": sex, "split": "train" if index == 0 else "validation"}
        for sex in ("female", "male")
        for index in range(3)
    ]
    states = ["CD4_Naïve", "CD8_Tem"]
    donor = np.repeat(np.arange(len(donors)), len(states) * cells)
    state = np.tile(np.repeat(np.arange(len(states)), cells), len(donors))
    rng = np.random.default_rng(49)
    with h5py.File(path, "w") as packed:
        packed.create_dataset("donor_index", data=donor)
        packed.create_dataset("state_index", data=state)
        packed.create_dataset("rna_reference_depth", data=np.full((2, 2), 90.0))
        manifest = {
            "version": PACK_VERSION,
            "id": "toy",
            "audit": {"pass": True},
            "donors": donors,
            "states": states,
            "axes": {},
            "targets": {},
        }
        for modality in MODALITIES:
            features = [f"{modality}-{index}" for index in range(5)]
            specs = [
                {
                    "feature": f"{label}__{features[ct]}",
                    "state": label,
                    "token": ct + 1,
                    "sexes": ["female", "male"],
                    "female_effect": 0.02 if modality == "rna" else 0.0,
                }
                for ct, label in enumerate(states)
            ]
            specs.append(
                {
                    **specs[0],
                    "sexes": ["female"],
                    "token": 4,
                    "feature": f"{states[0]}__{features[3]}",
                }
            )
            manifest["axes"][modality] = features
            manifest["targets"][modality] = specs
            values = rng.poisson(3, (len(donor), 7)).astype(np.int32)
            values[:, -1] += 30
            from scipy.sparse import csr_matrix

            sparse = csr_matrix(values)
            original = packed.create_group(f"original_{modality}")
            original.attrs["shape"] = sparse.shape
            for key in ("data", "indices", "indptr"):
                original.create_dataset(key, data=getattr(sparse, key))
            result = _store_modality(
                packed,
                modality,
                original,
                np.arange(len(donor))[::-1],
                np.arange(5),
                None,
                donor * len(states) + state,
                np.asarray([d["split"] == "train" for d in donors])[donor],
                np.ones(len(donor), dtype=bool),
                len(donors) * len(states),
                specs,
                11,
            )
            sizes = np.bincount(donor * len(states) + state)
            union = _training_targets(donors, states, specs, sizes, result, min_cells=2)
            packed.create_dataset(f"train_target_{modality}", data=union)
            official = _training_targets(
                [{**d, "split": "train"} for d in donors], states, specs, sizes, result, min_cells=2
            )
            official[[d["sex"] == "male" for d in donors], 2] = np.nan
            packed.create_dataset(f"target_{modality}", data=official)
            np.testing.assert_equal(packed[modality]["depth"][:], values[::-1].sum(1))
        packed.attrs["manifest"] = json.dumps(manifest)


class SchemeOneTest(unittest.TestCase):
    def test_nb_expectation_and_gradients(self):
        rate = torch.tensor([0.002, 128 / 3000, 200 / 3000], requires_grad=True)
        theta = torch.tensor([5.0, 1.0, 0.5], requires_grad=True)
        depth = 3000
        counts = np.arange(22000)
        expected = []
        for mu, dispersion in zip(rate.detach().numpy() * depth, theta.detach().numpy()):
            p = dispersion / (dispersion + mu)
            expected.append(
                (nbinom.pmf(counts, dispersion, p) * np.log1p(1e4 * counts / depth)).sum()
            )
        value = expected_nb_log1p(rate, theta, depth)
        fallback = expected_nb_log1p(rate, theta, depth, max_support=128)
        np.testing.assert_allclose(value.detach(), expected, atol=1e-4, rtol=0)
        np.testing.assert_allclose(fallback.detach(), expected, atol=1e-4, rtol=0)
        (value.sum() + fallback.sum()).backward()
        self.assertTrue(torch.isfinite(rate.grad).all())
        self.assertTrue(torch.isfinite(theta.grad).all())

    def test_subquery_and_source_mask(self):
        torch.manual_seed(42)
        ae = QuantitativeAE(5, 7).eval()
        source = torch.randn(2, 16, 32)
        target = torch.randn(2, 16, 32, requires_grad=True)
        whole, whole_theta = ae.generated_rates("rna", source, target, torch.arange(1, 6))
        tokens = torch.tensor([2, 4])
        partial, partial_theta = ae.generated_rates("rna", source, target, tokens)
        torch.testing.assert_close(whole[:, tokens - 1], partial)
        torch.testing.assert_close(whole_theta[:, tokens - 1], partial_theta)
        (gradient_a,) = torch.autograd.grad(whole[:, tokens - 1].sum(), target, retain_graph=True)
        (gradient_b,) = torch.autograd.grad(partial.sum(), target)
        torch.testing.assert_close(gradient_a, gradient_b)
        first = ae.generated_rates("rna", source, target, tokens, mask_source=True)[0]
        second = ae.generated_rates("rna", source * 123, target, tokens, mask_source=True)[0]
        torch.testing.assert_close(first, second)

    def test_union_targets_and_preload(self):
        with TemporaryDirectory() as folder:
            pack = Path(folder) / "toy.h5"
            _fixture(pack, cells=20)
            with PackedCima(pack) as disk, PackedCima(pack, preload=True) as ram:
                for m in MODALITIES:
                    rows = [16, 1, 35, 1, 0]
                    np.testing.assert_array_equal(disk.read(m, rows), ram.read(m, rows))
                    union = ram.training_targets(m)
                    self.assertTrue(np.isnan(union[~ram.training]).all())
                    self.assertTrue(np.isfinite(union[3, 2]))
                    self.assertTrue(np.isnan(ram.truth[m][3, 2]))
                    for reader in (disk, ram):
                        reader.meta["version"] = 1
                        np.testing.assert_allclose(
                            reader.training_targets(m), union, rtol=0, atol=1e-12
                        )
                        reader.meta["version"] = PACK_VERSION
                z = (
                    np.random.default_rng(47)
                    .normal(size=(len(ram.donor), 16, 32))
                    .astype(np.float32)
                )
                ctx = DonorContext(ram, z)
                z[~ram.training[ram.donor]] *= 100
                other = DonorContext(ram, z)
                for field in ("centers", "global_scale", "local_scale"):
                    np.testing.assert_array_equal(getattr(ctx, field), getattr(other, field))

    def test_directional_condition(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "toy.h5"
            _fixture(path)
            with PackedCima(path) as data:
                model = make_flow(data, Settings(), torch.device("cpu")).eval()
                inputs = torch.randn(2, 16, 32)
                t = torch.tensor([0.2, 0.7])
                condition = {"cell_type": torch.tensor([0, 1]), "donor": torch.randn(2, 69)}
                branches = model.donor_projection
                calls = []
                for mode, branch in branches.items():
                    self.assertEqual(branch(condition["donor"]).count_nonzero(), 0)
                    branch.register_forward_hook(
                        lambda module, args, output, key=mode: calls.append(key)
                    )
                for mode in branches:
                    model(inputs, inputs, t, condition=condition, mode=mode)
                self.assertEqual(calls, list(branches))
                self.assertNotEqual(
                    branches["rna_to_atac"][-1].weight.data_ptr(),
                    branches["atac_to_rna"][-1].weight.data_ptr(),
                )
                with self.assertRaisesRegex(ValueError, "explicit translation direction"):
                    model(inputs, inputs, t, condition=condition, mode="joint")

    def test_pipeline_and_leave_one(self):
        with TemporaryDirectory() as work:
            work = Path(work)
            pack = work / "toy.h5"
            _fixture(pack)
            settings = Settings(
                bf16=False,
                batch_size=4,
                flow_batch_size=4,
                pb_groups_per_direction=2,
                cache_batch_size=8,
                ae_steps=2,
                ae_validate_every=2,
                m1a_steps=1,
                m1b_steps=2,
                pb_every=1,
                pb_cells=2,
                pb_steps=1,
                eval_steps=2,
                min_cells=2,
                eval_cells=2,
            )
            device = torch.device("cpu")
            train_ae(pack, work, settings, device)
            train_flow(pack, work, settings, device)
            for checkpoint in ("oracle", "m1a", "m1b"):
                path = validate(pack, work, settings, device, checkpoint)
                result = pd.read_parquet(path / "predictions.parquet")
                self.assertTrue(np.isfinite(result["prediction"]).all())
                self.assertEqual(set(result["direction"]), {"rna_to_atac", "atac_to_rna"})
                self.assertEqual(set(result["decode"]), {"joint", "source_mask"})
                if checkpoint != "oracle":
                    self.assertEqual(
                        json.loads((path / "complete.json").read_text())["weight_kind"], "ema"
                    )
                    self.assertFalse(pd.read_parquet(path / "swap_pairs.parquet").empty)
                    folder = path / "features/atac_to_rna/male"
                    mask = pd.read_parquet(folder / "predicted_target_source_mask.parquet")
                    joint = pd.read_parquet(folder / "predicted_target.parquet")
                    self.assertEqual(mask.shape, (2, 2))
                    self.assertTrue(joint.columns.equals(mask.columns))
                    expected = result.query(
                        "direction == 'atac_to_rna' and sex == 'male' and "
                        "condition == 'correct' and decode == 'source_mask' and steps == 2"
                    )
                    np.testing.assert_allclose(
                        mask,
                        expected.pivot(
                            index="donor", columns="feature", values="prediction"
                        ).reindex_like(mask),
                    )
            with PackedCima(pack) as data:
                z = np.load(work / "latent_cache/rna.npy")
                context = DonorContext(data, z)
                rows = data.groups[0, 0]
                reference = (z[rows[1:]].mean(1) - context.centers[0]).mean(0)
                np.testing.assert_allclose(
                    context.rows(rows)[0, 32:64], reference / context.local_scale, atol=1e-3
                )
                np.testing.assert_array_equal(context.rows(rows)[0], context.rows(rows[:1])[0])
                other = context.full_group(3, np.array([0, 0]))
                np.testing.assert_allclose(
                    other[0, 32:64], context.state_means[3, 0] / context.local_scale, rtol=2e-6
                )
                np.testing.assert_array_equal(other[0], other[1])
                run = TranslationRun(data, work, settings, device, train_pb=True)
                for source in MODALITIES:
                    male_features = next(
                        cols for d, c, cols in run.eligible_groups(source) if d == 3 and c == 0
                    )
                    np.testing.assert_array_equal(male_features, [0, 2])
                state = torch.load(work / "stage2/m1b.ckpt", weights_only=True)
                self.assertEqual(state["weight_kind"], "ema")
                for stats in state["pb_coverage"].values():
                    self.assertEqual(
                        stats, {"eligible": 4, "visited": 4, "min_visits": 1, "max_visits": 1}
                    )
            log = [
                json.loads(line)
                for line in (work / "stage2/metrics.jsonl").read_text().splitlines()
            ]
            pb = next(record for record in log if "pseudobulk" in record)
            self.assertEqual(set(pb["pseudobulk"]), {"rna_to_atac", "atac_to_rna"})
            self.assertGreater(pb["weighted_pb_grad_norm"], 0.0)


if __name__ == "__main__":
    unittest.main()
