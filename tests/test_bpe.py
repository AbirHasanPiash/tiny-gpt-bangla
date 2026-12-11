import pytest

from tiny_gpt_bangla.bpe import PIECES, BPETokenizer, merge

TEXT = "আমি বাংলায় গান গাই। আমি বাংলার গান গাই। I sing in Bangla. I sing in Bangla too."


def trained(vocab_size: int = 400) -> BPETokenizer:
    tokenizer = BPETokenizer()
    tokenizer.train(TEXT * 20, vocab_size)
    return tokenizer


def test_merge() -> None:
    assert merge([5, 6, 6, 7, 9, 1], (6, 7), 99) == [5, 6, 99, 9, 1]


def test_karpathy_wikipedia_example() -> None:
    # The worked example from Wikipedia that minbpe also tests against.
    tokenizer = BPETokenizer()
    tokenizer.train("aaabdaaabac", 256 + 3)
    assert tokenizer.encode("aaabdaaabac") == [258, 100, 258, 97, 99]


@pytest.mark.parametrize("text", ["", "hello world", TEXT, "মিশ্র text ১২৩ 🙂", "unseen শব্দ"])
def test_round_trip(text: str) -> None:
    tokenizer = trained()
    assert tokenizer.decode(tokenizer.encode(text)) == text


def test_merges_compress_the_text() -> None:
    tokenizer = trained()
    assert len(tokenizer.encode(TEXT)) < len(TEXT.encode("utf-8")) / 2


def test_a_bangla_word_stays_in_one_piece() -> None:
    # The vowel signs must not split the word, and the space travels with the next word.
    assert PIECES.findall("আমি বাংলায়") == ["আমি", " বাংলায়"]


def test_save_and_load(tmp_path) -> None:
    tokenizer = trained()
    path = tmp_path / "bpe.json"
    tokenizer.save(path)
    loaded = BPETokenizer.load(path)
    assert loaded.encode(TEXT) == tokenizer.encode(TEXT)
