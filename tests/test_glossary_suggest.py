"""Glossary suggestions: mining near-misses from saved transcripts."""

from __future__ import annotations

from aivoice.text.glossary import Glossary, Term
from aivoice.text.suggest import (
    MinedText,
    find_candidates,
    gather_texts,
    suggest_candidates,
)


def _g(threshold: float = 0.99) -> Glossary:
    return Glossary(
        [
            Term("Kubernetes"),
            Term("Ayesha Khan", ("aisha khan",)),
            Term("PostgreSQL", ("postgres q l",)),
        ],
        fuzzy_threshold=threshold,
    )


def test_near_miss_below_threshold_becomes_a_candidate():
    texts = [
        MinedText("call.log", "we deploy to kubernetties tonight"),
        MinedText("call.log", "kubernetties is down again"),
    ]
    found = suggest_candidates(texts, _g(), min_count=1)
    assert found
    top = found[0]
    assert top.canonical == "Kubernetes"
    assert "kubernetties" in top.observed.lower()
    assert top.count == 2


def test_exact_terms_and_listed_variants_are_not_suggested():
    texts = [
        MinedText("a.log", "Kubernetes and Ayesha Khan are fine"),
        MinedText("a.log", "aisha khan already covers this spelling"),
        MinedText("a.log", "postgres q l is listed as a variant"),
    ]
    assert suggest_candidates(texts, _g(), min_count=1) == []


def test_a_term_plus_its_neighbour_is_not_a_candidate():
    """"Kubernetes and" scores 0.83 against "Kubernetes" but is not a variant."""
    assert suggest_candidates([MinedText("a.log", "Kubernetes and friends")], _g(), min_count=1) == []


def test_short_words_and_digits_are_ignored():
    texts = [MinedText("a.log", "the api is 1234 ok")]
    assert suggest_candidates(texts, _g(), min_count=1) == []


def test_min_score_filters_distant_words():
    texts = [MinedText("a.log", "the kuberflurble cluster")]
    assert suggest_candidates(texts, _g(), min_score=0.9, min_count=1) == []


def test_gather_reads_saved_transcripts_and_skips_rewrites(tmp_path):
    (tmp_path / "utt_0001.txt").write_text(
        '{"in": "kubernetties is slow", "out": "The cluster is slow", "mode": "rewrite"}',
        encoding="utf-8",
    )
    (tmp_path / "call.log").write_text(
        "2026-01-02 INFO aivoice.pipeline: [3] en: kubernetties again\n"
        "      corrected: Kubernetes again\n"
        "2026-01-02 INFO aivoice.pipeline: [4] en: glossary fixes: x->y\n",
        encoding="utf-8",
    )
    report = gather_texts([tmp_path])
    joined = [t.text for t in report.texts]
    assert report.notes == ()
    assert report.files_scanned == 2 and report.files_skipped == 0
    assert report.bytes_read > 0
    assert "kubernetties is slow" in joined
    assert "kubernetties again" in joined
    assert all("The cluster" not in t for t in joined)  # rewrite output
    assert all("x->y" not in t for t in joined)  # fixes are post-repair


def test_gather_reports_missing_paths(tmp_path):
    report = gather_texts([tmp_path / "nope"])
    assert report.texts == ()
    assert report.notes and "not found" in report.notes[0]


def test_gather_rejects_binary_files_and_counts_them(tmp_path):
    (tmp_path / "blob.log").write_bytes(b"\x00\x01\x02binary")
    report = gather_texts([tmp_path])
    assert report.texts == ()
    assert report.files_scanned == 0 and report.files_skipped == 1


def test_gather_stops_at_the_file_limit(tmp_path):
    for i in range(3):
        (tmp_path / f"{i}.log").write_text("[1] en: hi there", encoding="utf-8")
    report = gather_texts([tmp_path], max_files=2)
    assert report.files_scanned == 2
    assert any("stopped after 2 files" in note for note in report.notes)


def test_gather_stops_at_the_byte_budget(tmp_path):
    for i in range(3):
        (tmp_path / f"{i}.log").write_text("[1] en: " + "x" * 100, encoding="utf-8")
    report = gather_texts([tmp_path], max_total_bytes=50)
    assert report.files_scanned == 1
    assert report.files_skipped == 2
    assert any("of logs" in note for note in report.notes)


def test_new_proper_nouns_are_suggested_as_terms():
    texts = [
        MinedText("a.log", "we met Nexora Labs yesterday"),
        MinedText("b.log", "i told Nexora Labs about the plan"),
    ]
    _variants, terms, stats = find_candidates(texts, _g(), min_count=1)
    assert any(c.canonical == "Nexora Labs" and c.kind == "new_term" for c in terms)
    assert all(c.kind == "new_term" for c in terms)
    assert stats.windows > 0 and stats.comparisons > 0


def test_sentence_initial_common_words_are_not_new_terms():
    texts = [
        MinedText("a.log", "Deploy is finished"),
        MinedText("b.log", "Deploy is done"),
        MinedText("c.log", "The release is fine"),
    ]
    _, terms, _ = find_candidates(texts, _g(), min_count=1)
    assert all(c.canonical not in {"Deploy", "The"} for c in terms)


def test_new_terms_respect_min_count_and_the_no_new_terms_switch():
    texts = [MinedText("a.log", "we met Nexora Labs")]
    _, terms, _ = find_candidates(texts, _g(), min_count=2)
    assert terms == []
    _, terms, _ = find_candidates(
        [MinedText("a.log", "we met Nexora Labs"), MinedText("b", "Nexora Labs again")],
        _g(),
        min_count=1,
        include_new_terms=False,
    )
    assert terms == []


def test_weekdays_and_months_are_not_suggested_as_new_terms():
    texts = [
        MinedText("a.log", "the review is scheduled for Tuesday at 4.30"),
        MinedText("b.log", "we ship on Tuesday and review in March"),
    ]
    _, terms, _ = find_candidates(texts, _g(), min_count=1)
    assert terms == []


def test_trigram_prefilter_keeps_real_candidates_and_cuts_comparisons():
    filler = [Term(f"Project {i:02d}") for i in range(30)]
    glossary = Glossary([*_g().terms, *filler], fuzzy_threshold=0.99)
    texts = [MinedText("a.log", "we deploy to kubernetties tonight")]
    variants, _terms, stats = find_candidates(texts, glossary, min_count=1)
    assert any("kubernett" in c.observed for c in variants)
    # The prefilter must score fewer windows than a full cross-product.
    assert stats.comparisons < stats.windows * len(glossary.terms)


def test_candidates_are_ranked_by_repetition():
    texts = [MinedText("a", "kubernetties one")] * 1 + [
        MinedText("a", "post gress two")
    ] * 3
    found = suggest_candidates(texts, _g(), min_count=1)
    assert found[0].canonical == "PostgreSQL"
    assert found[0].count == 3
