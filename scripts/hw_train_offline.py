#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2.0", "pyyaml>=6", "torch>=2.6", "pillow>=10"]
# ///
"""Train the offline image model on images rendered from prepared BRUSH data.

Output: work/offline/images.npz (cache), checkpoints/offline/<run-name>/{last,best}.pt
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from handwriting.training import offline_trainer
from handwriting.utils import config, logging


def main():
    p = config.base_parser(__doc__, force_help="overwrite an existing run of the same name")
    p.add_argument("--run-name", default="default")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--prepare-only", action="store_true", help="build the image cache and stop")
    p.add_argument("--rebuild-cache", action="store_true", help="re-render the image cache")
    p.add_argument("--init-content", help="online checkpoint whose content encoder to copy")
    p.add_argument("--device", default="auto")
    args = p.parse_args()
    cfg = config.load_config(args)
    log = logging.setup("train_offline", cfg["paths"]["logs"])
    offline_trainer.run(cfg, args.run_name, args.resume, args.force, args.rebuild_cache, args.prepare_only,
                        args.init_content, args.device, log)


if __name__ == "__main__":
    main()
