from __future__ import annotations

import argparse
from pathlib import Path

from scflowdiff.translation import preflight_translation, run_translation


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a 30k+30k translation workflow")
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--repository-root", type=Path, default=Path.cwd())
    parser.add_argument(
        "--stage",
        choices=("preflight", "stage1", "stage2", "evaluate", "both", "all"),
        default="all",
    )
    parser.add_argument("--weights-root", type=Path, help="Directory containing evaluation weights")
    args = parser.parse_args()
    if args.weights_root is not None and args.stage != "evaluate":
        parser.error("--weights-root requires --stage evaluate")
    preflight_translation(args.config, repository_root=args.repository_root)
    if args.stage != "preflight":
        run_translation(
            args.config, repository_root=args.repository_root, stage=args.stage,
            weights_root=args.weights_root,
        )


if __name__ == "__main__":
    main()
