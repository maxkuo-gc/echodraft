"""Which tokens a finished draft model picks among."""

from __future__ import annotations

import json
from collections.abc import Iterable, Mapping
from pathlib import Path

from huggingface_hub import hf_hub_download


def load_vocabulary(model: str) -> dict[str, int]:
    """The vocab.json of a Qwen3-ASR model: tokens in the byte-to-character code of GPT-2, and their ids."""
    folder = Path(model)
    path = folder / "vocab.json" if folder.is_dir() else Path(hf_hub_download(model, "vocab.json"))
    vocabulary: dict[str, int] = json.loads(path.read_text(encoding="utf-8"))
    return vocabulary


def _byte_of() -> dict[str, int]:
    """GPT-2 writes every byte as a printable character. This is the way back."""
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    others = [byte for byte in range(256) if byte not in printable]
    return {chr(byte): byte for byte in printable} | {chr(256 + n): byte for n, byte in enumerate(others)}


def is_common(text: str) -> bool:
    """Whether a token can turn up in any Chinese or English transcript: Chinese characters, English words in
    lower, title or upper case, digits, spaces, and pieces of a character that takes several tokens."""
    word = text.strip()
    if "\ufffd" in text or not word or word.isdigit():
        return True
    if all("\u4e00" <= c <= "\u9fff" for c in word):
        return True
    if all(c.isascii() and (c.isalpha() or c in "'-") for c in word):
        letters = word.replace("'", "").replace("-", "")
        return letters.islower() or letters.istitle() or letters.isupper()
    return False


def scored_tokens(vocabulary: Mapping[str, int], answers: Iterable[int]) -> list[int]:
    """The tokens of the training answers and every `is_common` token, by id."""
    byte_of = _byte_of()
    common = {
        token
        for coded, token in vocabulary.items()
        if all(c in byte_of for c in coded)
        and is_common(bytes(byte_of[c] for c in coded).decode("utf-8", "replace"))
    }
    return sorted(common | set(answers))
