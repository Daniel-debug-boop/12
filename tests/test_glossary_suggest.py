"""Glossary suggestions: mining near-misses from saved transcripts."""

from __future__ import annotations

from aivoice.text.glossary import Glossary, Term
from aivoice.text.suggest import MinedText, gather_texts, suggest_candidates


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
    texts, notes = gather_texts([tmp_path])
    joined = [t.text for t in texts]
    assert notes == []
    assert "kubernetties is slow" in joined
    assert "kubernetties again" in joined
    assert all("The cluster" not in t for t in joined)  # rewrite output
    assert all("x->y" not in t for t in joined)  # fixes are post-repair


def test_gather_reports_missing_paths(tmp_path):
    texts, notes = gather_texts([tmp_path / "nope"])
    assert texts == [] and notes and "not found" in notes[0]


def test_gather_rejects_binary_files(tmp_path):
    (tmp_path / "blob.log").write_bytes(b"\x00\x01\x02binary")
    texts, _ = gather_texts([tmp_path])
    assert texts == []


def test_candidates_are_ranked_by_repetition():
    texts = [MinedText("a", "kubernetties one")] * 1 + [
        MinedText("a", "post gress two")
    ] * 3
    found = suggest_candidates(texts, _g(), min_count=1)
    assert found[0].canonical == "PostgreSQL"
    assert found[0].count == 3
