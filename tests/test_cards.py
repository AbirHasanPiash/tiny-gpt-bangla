"""The cards must show the measured numbers, and pick the example pair by rule."""

from pathlib import Path

from tiny_gpt_bangla.cards import card_one, card_two, chips, read_ratios, typical_pair

TABLE = (
    "Sentences: 200 English/Bangla pairs from FLORES. Intervals: 95% bootstrap.\n\n"
    "| Tokenizer | English tokens/sentence | Bangla tokens/sentence | Bangla / English | 95% CI |\n"
    "|---|---|---|---|---|\n"
    "| my BPE (trained on mixed text) | 32.3 | 31.7 | 0.98x | 0.96-1.00 |\n"
    "| claude-haiku-5-5 | 41.0 | 110.3 | 2.69x | 2.62-2.76 |\n"
)


def words(text: str) -> int:
    return len(text.split())


def test_read_ratios_puts_the_largest_first(tmp_path: Path) -> None:
    path = tmp_path / "token_costs.md"
    path.write_text(TABLE, encoding="utf-8")
    assert read_ratios(path) == [
        ("claude-haiku-5-5", 2.69, 2.62, 2.76),
        ("my BPE (trained on mixed text)", 0.98, 0.96, 1.0),
    ]


def test_the_typical_pair_is_the_short_one_closest_to_the_average() -> None:
    pairs = [
        {"en": "a b", "bn": "a b c d"},  # 2.0
        {"en": "a b c", "bn": "a b c"},  # 1.0
        {"en": "a b c d e f g h", "bn": "a b c d e f g h i j k l"},  # 1.5, too long to show
    ]
    # Over all three pairs the ratio is 19 / 13 = 1.46: closest to 1.0 of the two short ones.
    assert typical_pair(pairs, words, max_chars=6) == pairs[1]


def test_chips_mark_word_ends_and_lone_vowel_signs_and_escape_html() -> None:
    assert chips([" গ", "\u09be\u0987", "<b>", " "]) == (
        '<span class="tok">গ</span>'
        '<span class="tok">\u25cc\u09be\u0987</span>'
        '<span class="tok e">&lt;b&gt;</span>'
        '<span class="tok">\u2423</span>'
    )


def test_card_one_shows_every_ratio_and_the_largest_in_the_headline(tmp_path: Path) -> None:
    path = tmp_path / "token_costs.md"
    path.write_text(TABLE, encoding="utf-8")
    page = card_one(read_ratios(path), vocab_size=20_000, pairs=200)
    assert "2.69&times;" in page
    assert "0.98&times;" in page
    assert "up to 2.7&times; as many tokens" in page
    assert "20,000-token BPE" in page


def test_card_two_counts_the_tokens_in_each_row() -> None:
    page = card_two("One two.", [("English", "o200k_base", ["One", " two", "."])], "a note")
    assert "o200k_base &middot; 3 tokens" in page
    assert "&ldquo;One two.&rdquo;" in page
