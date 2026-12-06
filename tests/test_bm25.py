from recall_memory import bm25


def test_words_drop_stopwords_and_plurals() -> None:
    assert bm25.words("The kittens were chasing two mice") == ["kitten", "chasing", "two", "mice"]


def test_typo_is_fixed() -> None:
    ix = bm25.Index(["we adopted a golden retriever puppy", "the bakery sells sourdough"])
    assert ix.fix("retreiver") == "retriever"
    assert [i for _, i in ix.score("retreiver")] == [0]


def test_rare_word_outranks_common() -> None:
    ix = bm25.Index([
        "pasta dinner with garlic",
        "pasta lunch at the office",
        "pasta salad for the picnic",
        "saffron risotto dinner",
    ])
    rare = dict((i, s) for s, i in ix.score("saffron"))
    common = dict((i, s) for s, i in ix.score("pasta"))
    assert rare[3] > max(common.values())


def test_codes_and_rrf() -> None:
    assert bm25.codes("ticket TRV-2291-x and code 7KQ2ZP") == {"trv-2291-x", "7kq2zp"}
    fused = bm25.rrf([1, 2], [2, 3])
    assert max(fused, key=lambda i: fused[i]) == 2
