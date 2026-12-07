"""Command-line entry points for the direct molecular readout pilot."""

import argparse
import json
from pathlib import Path

from filelock import FileLock
import yaml


REPOSITORY = Path(__file__).resolve().parents[3]


def _resolve(root, value):
    path = Path(value)
    return path if path.is_absolute() else root / path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=REPOSITORY)
    parser.add_argument(
        "--config", type=Path, default=Path("configs/downstream/immune_age/scheme1_seed42.yaml")
    )
    parser.add_argument("--pack", type=Path, help="Portable HDF5 pack override")
    parser.add_argument("--output", type=Path, help="Output directory override")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("prepare", help="Audit and export only the fixed development donors")
    commands.add_parser("train-ae", help="Train the shared quantitative AE")
    commands.add_parser("train-flow", help="Train M1a and continue with M1b")
    validate = commands.add_parser("validate", help="Score on the fixed validation donors")
    validate.add_argument("--checkpoint", choices=("oracle", "m1a", "m1b", "both"), default="both")
    validate.add_argument(
        "--skip-swap", action="store_true", help="Omit exhaustive swaps for a smoke test"
    )
    for action in ("train-ae", "train-flow", "validate"):
        commands.choices[action].add_argument("--device", default="cuda")
    clock = commands.add_parser("clock", help="Run one frozen clock on locked feature tables")
    clock.add_argument("--source", type=Path, required=True)
    clock.add_argument("--target", type=Path, required=True)
    clock.add_argument("--clock-dir", type=Path, required=True)
    clock.add_argument("--direction", choices=("rna_to_atac", "atac_to_rna"), required=True)
    clock.add_argument("--destination", type=Path, required=True)
    args = parser.parse_args(argv)
    root = args.root.resolve()
    with _resolve(root, args.config).open(encoding="utf-8") as handle:
        config = yaml.safe_load(handle)
    output = _resolve(root, args.output or config["output"])
    pack = _resolve(root, args.pack or config["pack"])
    if args.action == "prepare":
        from scflowdiff.core.scheme1_data import prepare_cima

        pack.parent.mkdir(parents=True, exist_ok=True)
        with FileLock(str(pack) + ".lock", timeout=0):
            audit = prepare_cima(
                _resolve(root, config["paired"]),
                _resolve(root, config["raw_rna"]),
                _resolve(root, config["contracts"]),
                pack,
                block_rows=config.get("block_rows", 2048),
            )
        print(json.dumps(audit, indent=2), flush=True)
        if not audit["pass"]:
            raise SystemExit("Phase 0 mismatch. Inspect the development audit parquet.")
        return
    if args.action == "clock":
        from scflowdiff.downstream.immune_age.scheme1 import read_frozen_clock

        read_frozen_clock(
            args.source, args.target, args.clock_dir, args.direction, args.destination
        )
        return
    import torch

    from scflowdiff.training.scheme1 import Settings, train_ae, train_flow

    settings = Settings(**config["settings"])
    dev = torch.device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this environment")
    if dev.type == "cuda" and settings.bf16 and not torch.cuda.is_bf16_supported():
        parser.error("This device does not support BF16. Set settings.bf16 to false.")
    output.mkdir(parents=True, exist_ok=True)
    with FileLock(str(output / ".scheme1.lock"), timeout=0):
        if args.action == "train-ae":
            train_ae(pack, output, settings, dev)
        elif args.action == "train-flow":
            train_flow(pack, output, settings, dev)
        else:
            from scflowdiff.downstream.immune_age.scheme1 import validate as evaluate

            checkpoints = ("m1a", "m1b") if args.checkpoint == "both" else (args.checkpoint,)
            for checkpoint in checkpoints:
                print(
                    evaluate(pack, output, settings, dev, checkpoint, swap=not args.skip_swap),
                    flush=True,
                )


if __name__ == "__main__":
    main()
