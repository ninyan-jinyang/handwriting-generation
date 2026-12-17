#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "pyyaml>=6", "torch>=2.6"]
# ///
"""Train the online trajectory model.

--stage pretrain  all parameters, BRUSH writers      (needs hw_prepare_brush.py)
--stage adapt     adapt.trainable only, your glyphs  (needs hw_prepare_personal.py and --init)
Output: checkpoints/online/<run-name>/{last,best}.pt and metrics.jsonl
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from handwriting.training import online_trainer
from handwriting.utils import config, logging


def main():
    p = config.base_parser(__doc__, force_help="overwrite an existing run of the same name")
    p.add_argument("--stage", choices=["pretrain", "adapt"], default="pretrain")
    p.add_argument("--run-name", help="default: the stage name")
    p.add_argument("--init", help="checkpoint to adapt from")
    p.add_argument("--resume", action="store_true", help="continue <run-name> from last.pt")
    p.add_argument("--device", default="auto", help="auto|cpu|cuda|cuda:1")
    args = p.parse_args()
    cfg = config.load_config(args)
    log = logging.setup("train_online", cfg["paths"]["logs"])
    online_trainer.run(cfg, args.stage, args.run_name or args.stage, args.init, args.resume, args.force,
                       args.device, log)


if __name__ == "__main__":
    main()
