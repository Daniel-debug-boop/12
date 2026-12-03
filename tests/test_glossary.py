"""Glossary: transcript repair, masking, and fact-loss protection."""

from __future__ import annotations

from aivoice.text.glossary import Glossary, Term


def _g() -> Glossary:
    return Glossary(
        [
            Term("Kubernetes", ("cooper netties", "k8s")),
            Term("Ayesha Khan", ("aisha khan",)),
            Term("INR 4,500", ("4500 rupees", "forty five hundred rupees")),
        ],
        protected_patterns=[r"\b(?:USD|INR)\s?\d[\d,]*(?:\.\d+)?\b"],
        fuzzy_threshold=0.88,
    )


def test_shipped_glossary_pins_the_product_name_and_feeds_stt_prompt():
    from pathlib import Path

    path = Path(__file__).resolve().parents[1] / "config" / "glossary.json"
    g = Glossary.load(path)
    text, fixes = g.correct_transcript("Hello from ClangPyte.")
    assert text == "Hello from KlangPipe."
    assert fixes and fixes[0].exact
    text, _ = g.correct_transcript("using PiperText to speech")
    assert text == "using Piper text to speech"
    assert "KlangPipe" in (g.stt_prompt() or "")


def test_exact_variant_correction():
    text, fixes = _g().correct_transcript("we deploy to cooper netties tonight")
    assert "Kubernetes" in text
    assert fixes and fixes[0].exact


def test_fuzzy_correction():
    text, fixes = _g().correct_transcript("the kubernetis cluster is down")
    assert "Kubernetes" in text
    assert any(not f.exact for f in fixes)


def test_does_not_touch_unrelated_words():
    text, fixes = _g().correct_transcript("the cooperative team met yesterday")
    assert "Kubernetes" not in text
    assert not fixes


def test_mask_and_restore_roundtrip():
    g = _g()
    masked = g.protect("Kubernetes costs INR 5000 and Ayesha Khan approved it")
    assert "Kubernetes" not in masked.text
    assert "Ayesha Khan" not in masked.text
    assert "INR 5000" not in masked.text
    restored, lossless = g.restore(masked.text, masked)
    assert lossless
    assert "Kubernetes" in restored and "Ayesha Khan" in restored and "INR 5000" in restored


def test_fact_loss_falls_back_to_original():
    g = _g()
    original = "Kubernetes costs INR 5000"
    masked = g.protect(original)
    out = g.apply_llm_output(original, "The cluster is expensive.", masked, strict=True)
    assert out == original


def test_empty_llm_output_falls_back():
    g = _g()
    masked = g.protect("Kubernetes is ready")
    assert g.apply_llm_output("Kubernetes is ready", "", masked) == "Kubernetes is ready"


def test_stt_prompt_lists_canonical_terms():
    prompt = _g().stt_prompt()
    assert "Kubernetes" in prompt and "Ayesha Khan" in prompt


def test_llm_can_reorder_masks():
    g = _g()
    masked = g.protect("Ayesha Khan approved INR 4,500 for Kubernetes")
    # Model reorders the sentence but keeps the masks.
    llm = f"{masked.text.split()[0]} approved the budget for {masked.text.split()[-1]}"
    out = g.apply_llm_output("Ayesha Khan approved INR 4,500 for Kubernetes", llm, masked)
    assert "Ayesha Khan" in out and "Kubernetes" in out


def test_restore_accepts_loose_mask_spellings():
    """A 1B model rewrites masks; the fact must still come back."""
    import re

    g = _g()
    masked = g.protect("Kubernetes costs INR 5000")
    loose = re.sub(
        r"\[\[([TP])(\d+)\]\]",
        lambda m: f"[[{m.group(1).lower()} {m.group(2)}]]",
        masked.text,
    )
    restored, lossless = g.restore(loose, masked)
    assert lossless
    assert "[[" not in restored
    assert "Kubernetes" in restored and "INR 5000" in restored


def test_restore_normalises_fullwidth_brackets():
    g = _g()
    masked = g.protect("Ayesha Khan approved it")
    fullwidth = masked.text.replace("[[", "【").replace("]]", "】")
    restored, lossless = g.restore(fullwidth, masked)
    assert lossless and "Ayesha Khan" in restored


def test_invented_mask_is_removed_not_spoken():
    g = _g()
    masked = g.protect("Kubernetes is ready")
    out, lossless = g.restore(f"{masked.text} and [[T9]] too", masked)
    assert lossless  # T9 stands for no source fact
    assert "[[" not in out and "T9" not in out
    assert "Kubernetes" in out


def test_cjk_term_is_masked_inside_unspaced_text():
    g = Glossary([Term("東京")])
    masked = g.protect("東京で会議をします")
    assert "東京" not in masked.text
    key = next(iter(masked.mapping))
    out = g.apply_llm_output("東京で会議をします", f"会議は{key}です", masked)
    assert "会議は東京です" == out


def test_empty_glossary_is_inert():
    g = Glossary()
    text, fixes = g.correct_transcript("anything at all")
    assert text == "anything at all" and not fixes
    assert g.stt_prompt() is None


def test_number_fidelity_rejects_invented_integer():
    g = Glossary()
    original = "The price is 4500 rupees."
    masked = g.protect(original)
    out = g.apply_llm_output(original, "The price is 4500 and the total is 1200.", masked)
    assert out == original


def test_number_fidelity_accepts_same_number_different_separators():
    g = Glossary()
    original = "The price is 4,500 rupees."
    masked = g.protect(original)
    out = g.apply_llm_output(original, "The price is 4500 rupees.", masked)
    assert out == "The price is 4500 rupees."


def test_number_fidelity_rejects_invented_decimal():
    g = Glossary()
    original = "It costs 4.5 dollars."
    masked = g.protect(original)
    out = g.apply_llm_output(original, "It costs 4.5 and the tax is 0.5 dollars.", masked)
    assert out == original


def test_number_fidelity_rejects_invented_time():
    g = Glossary()
    original = "The meeting is at 4:30."
    masked = g.protect(original)
    out = g.apply_llm_output(original, "The meeting is at 5:00.", masked)
    assert out == original


def test_number_fidelity_accepts_reordered_same_numbers():
    g = Glossary()
    original = "Pay 100 now and 200 later."
    masked = g.protect(original)
    out = g.apply_llm_output(original, "Pay 200 later and 100 now.", masked)
    assert "100" in out and "200" in out


def test_number_fidelity_handles_unicode_digits():
    from aivoice.text.glossary import _numbers

    assert _numbers("قیمت ٤٥٠٠ روپے") == {"4500"}
    assert _numbers("قیمت ۴۵۰۰ روپے") == {"4500"}


def test_number_fidelity_rejects_invented_number_in_urdu_output():
    g = Glossary()
    original = "قیمت 4,500 روپے اور دیلیوری کل ہے۔"
    masked = g.protect(original)
    out = g.apply_llm_output(
        original, "قیمت 4,500 روپے اور کل کل ہے۔", masked
    )
    # no invented numbers -> accepted
    assert "4500" in out or "4,500" in out


def test_number_fidelity_falls_back_on_hallucinated_total():
    g = Glossary()
    original = "The price is 4,500 rupees and the delivery is tomorrow."
    masked = g.protect(original)
    out = g.apply_llm_output(
        original, "The price is 4,500 rupees and the total is 1,200.", masked
    )
    assert out == original
