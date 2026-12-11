from tiny_gpt_bangla.token_costs import bootstrap_ratio, measure, without_wrapper


def test_ratio_of_identical_counts_is_one() -> None:
    assert bootstrap_ratio([3, 4, 5], [3, 4, 5]) == (1.0, 1.0)


def test_interval_contains_the_observed_ratio() -> None:
    english = [10 + i % 7 for i in range(200)]
    bangla = [2 * n + i % 5 for i, n in enumerate(english)]
    low, high = bootstrap_ratio(english, bangla)
    observed = sum(bangla) / sum(english)
    assert low <= observed <= high


def test_measure_with_a_fake_tokenizer() -> None:
    pairs = [{"en": "one two", "bn": "এক দুই তিন চার"}, {"en": "three", "bn": "পাঁচ ছয়"}]
    row = measure("words", lambda text: len(text.split()), pairs)
    assert row.english_mean == 1.5
    assert row.bangla_mean == 3.0
    assert row.ratio == 2.0


def test_a_fixed_per_request_overhead_is_removed() -> None:
    # Like gemini-4-hydrogen's counter: 34 extra tokens on every request.
    count = without_wrapper(lambda text: len(text.split()) + 34)
    assert count("one two three") == 3
    assert count("এক দুই তিন চার") == 4
