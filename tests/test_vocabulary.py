import json

import pytest

from qwen3_asr_draft.vocabulary import _byte_of, is_common, load_vocabulary, scored_tokens


def _coded(text: str | bytes) -> str:
    """A token as vocab.json writes it."""
    character = {byte: c for c, byte in _byte_of().items()}
    return "".join(character[b] for b in (text if isinstance(text, bytes) else text.encode()))


@pytest.mark.parametrize("text", ["\u4f60\u597d", " the", "The", "NASA", "don't", "7", " ", "\ufffd"])
def test_common_tokens(text):
    assert is_common(text)


@pytest.mark.parametrize("text", ["getElementById", "caf\u00e9", "\u3053\u3093", "();", "a1", "\u4f60a"])
def test_uncommon_tokens(text):
    assert not is_common(text)


def test_every_byte_has_one_character():
    assert sorted(_byte_of().values()) == list(range(256))


def test_scored_tokens(tmp_path):
    texts = ["\u4f60\u597d", " the", "getElementById", "();", b"\xe4\xbd"]
    (tmp_path / "vocab.json").write_text(json.dumps({_coded(t): n for n, t in enumerate(texts)}))
    vocabulary = load_vocabulary(str(tmp_path))
    # Chinese, English and a piece of a character; a token of the answers is kept whatever it is, and so are
    # special tokens, which vocab.json does not list
    assert scored_tokens(vocabulary, [3, 151_645, 3]) == [0, 1, 3, 4, 151_645]
