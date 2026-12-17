from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def resolve(path) -> Path:
    """Relative paths are relative to the repository root, never to the current directory."""
    p = Path(path).expanduser()
    return p if p.is_absolute() else ROOT / p
