import argparse
import copy

import yaml

from .paths import resolve

DEFAULT = "configs/hw_default.yaml"


def base_parser(description, force_help=None):
    p = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter,
                                epilog="Relative paths are resolved against the repository root.")
    p.add_argument("--config", default=DEFAULT, help=f"configuration file (default: {DEFAULT})")
    p.add_argument("--set", action="append", default=[], metavar="KEY=VALUE",
                   help="override a config value, e.g. --set train.batch_size=8 (repeatable)")
    if force_help:
        p.add_argument("--force", action="store_true", help=force_help)
    return p


def load_config(args):
    path = resolve(args.config)
    if not path.is_file():
        raise SystemExit(f"Config file not found: {path}")
    cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
    defaults = yaml.safe_load(resolve(DEFAULT).read_text(encoding="utf-8"))
    merged = _merge(copy.deepcopy(defaults), cfg, "")
    for item in args.set:
        key, sep, value = item.partition("=")
        if not sep:
            raise SystemExit(f"--set needs KEY=VALUE, got {item!r}")
        node = merged
        parts = key.split(".")
        for part in parts[:-1]:
            node = node.get(part) if isinstance(node, dict) else None
        if not isinstance(node, dict) or parts[-1] not in node:
            raise SystemExit(f"Unknown config key: {key}")
        node[parts[-1]] = yaml.safe_load(value)
    return merged


def _merge(base, new, prefix):
    for k, v in (new or {}).items():
        if k not in base:
            raise SystemExit(f"Unknown config key: {prefix}{k}")
        if isinstance(base[k], dict):
            _merge(base[k], v, f"{prefix}{k}.")
        else:
            base[k] = v
    return base
