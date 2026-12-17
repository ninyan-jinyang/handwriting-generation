"""Fixed vocabulary (BRUSH's character set). Index 0 is reserved for padding."""
CHARS = ' !"#$%&\'()*+,-./0123456789:;<=>?ABCDEFGHIJKLMNOPQRSTUVWXYZ[]abcdefghijklmnopqrstuvwxyz'
STOI = {c: i + 1 for i, c in enumerate(CHARS)}
VOCAB = len(CHARS) + 1
# Common typographic characters are mapped to ASCII only when the caller says so (and it is logged).
FOLD = {"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"', "\u2013": "-", "\u2014": "-"}


def unsupported(text):
    return sorted({c for c in text if c not in STOI})


def encode(text):
    bad = unsupported(text)
    if bad:
        raise ValueError(f"Unsupported characters {bad}; supported set: {CHARS!r}")
    return [STOI[c] for c in text]
