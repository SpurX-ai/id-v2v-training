"""Run dataset discovery, object curation, and a configured fine-tuning backend."""

import argparse
from pathlib import Path

from backends.finetuning import STAGES, run

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=(*STAGES, "all"))
    parser.add_argument(
        "--config", type=Path, default=Path(__file__).with_name("config.json")
    )
    args = parser.parse_args()
    run(args.config, args.stage)
