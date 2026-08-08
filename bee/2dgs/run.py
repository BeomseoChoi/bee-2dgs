import argparse
from pathlib import Path

from .loader import config_loader


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--mode", choices=["train", "test", "view"], required=True)
    parser.add_argument("--config", default=None, type=Path)
    args, _ = parser.parse_known_args()

    if args.mode == "train":
        from .train import run
    elif args.mode == "test":
        from .test import run
    else:
        from .view import run

    config_dir = (
        args.config
        if args.config is not None
        else Path(__file__).resolve().parent / "config"
    )
    config = config_loader.parse(config_dir, parents=[parser], mode=args.mode)
    run(config)
