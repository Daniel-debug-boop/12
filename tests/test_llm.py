from __future__ import annotations

from aivoice.config import LlmConfig
from aivoice.stages.llm import Rewriter, rewrite_preserves_content


def test_rewrite_cache_bypass_always_reaches_the_model(monkeypatch):
    calls: list[str] = []

    def fake_stream(text, *, mode="rewrite", target_language=None, should_stop=None):
        calls.append(text)
        return iter(["The market price was 4500 rupees yesterday."])

    rewriter = Rewriter(LlmConfig())
    monkeypatch.setattr(rewriter, "stream", fake_stream)
    text = "i has went to the market yesterday and the price is 4500 rupees"

    rewriter.rewrite(text, cache=False)
    rewriter.rewrite(text, cache=False)

    # The benchmark repeats one sentence, so a cached run would measure nothing.
    assert calls == [text, text]

    rewriter.rewrite(text)
    rewriter.rewrite(text)
    assert calls == [text, text, text]


def test_rewrite_prompt_preserves_punctuation_cues():
    system = Rewriter(LlmConfig())._messages("Wait... really?!", "rewrite", None)[0]["content"]

    assert "Do not omit, add, summarize or shorten" in system
    assert "Preserve greetings and forms of address." in system
    assert "commas" in system
    assert "ellipses" in system
    assert "exclamation marks" in system
    assert "question marks" in system


def test_translation_prompt_preserves_punctuation_cues():
    system = Rewriter(LlmConfig())._messages("Wait... really?!", "translate", "Urdu")[0]["content"]

    assert "Translate every clause" in system
    assert "ellipses" in system
    assert "question marks" in system


def test_rewrite_content_guard_rejects_dropped_opening_clause():
    source = (
        "And so, my fellow Americans, ask not what your country can do for you, "
        "ask what you can do for your country."
    )
    rewrite = "Do not ask what your country can do for you, ask what you can do for your country."

    assert not rewrite_preserves_content(source, rewrite)


def test_rewrite_content_guard_allows_punctuation_and_small_grammar_edits():
    source = "I has went to the store, and then I come back."
    rewrite = "I went to the store, and then I came back."

    assert rewrite_preserves_content(source, rewrite)


def test_rewrite_content_guard_accepts_filler_heavy_speech():
    """Filler and stutters are what a rewrite deletes; they are not content."""
    source = "so um basically we was going to the the shop yesterday and it cost too much money you know"
    rewrite = "We were going to the shop yesterday, and it cost too much money."

    assert rewrite_preserves_content(source, rewrite)


def test_rewrite_content_guard_treats_inflections_as_the_same_word():
    source = "So basically we was going to the shop, and it cost too much money."
    rewrite = "So basically, we were going to the shop. It costs too much money."

    assert rewrite_preserves_content(source, rewrite)


def test_rewrite_content_guard_still_rejects_invented_detail():
    source = "the meeting is at noon on friday"
    rewrite = "The meeting is scheduled for Friday at 2 p.m."

    assert not rewrite_preserves_content(source, rewrite)


def test_rewrite_token_budget_scales_with_the_input():
    """Each spare token costs ~77 ms of worst-case wait at ~13 tok/s."""
    from aivoice.stages.llm import token_budget_for

    # A short utterance gets a short budget instead of the 32-token cap.
    assert token_budget_for("thanks", 32) == 11
    assert token_budget_for("hello there friend", 32) == 17
    # Long input still cannot exceed the configured cap.
    assert token_budget_for(" ".join(["word"] * 40), 32) == 32
    # Never too small to finish a rewrite.
    assert token_budget_for("", 32) == 8


def test_repeated_tail_only_flags_a_real_loop():
    from aivoice.stages.llm import repeated_tail

    assert repeated_tail("the meeting is at noon " * 3)
    assert not repeated_tail("very very very good")
    assert not repeated_tail("we can do that, and then we can do more")


def test_stream_stops_generation_when_the_model_loops():
    from aivoice.config import LlmConfig
    from aivoice.stages import llm as llm_mod

    class _Looping:
        def create_chat_completion(self, messages, **params):
            for _ in range(40):
                yield {"choices": [{"delta": {"content": " and then we can"}}]}

    rw = llm_mod.Rewriter(LlmConfig())
    rw._llm = _Looping()
    pieces = list(rw.stream("do a thing"))
    text = "".join(pieces)
    assert len(pieces) < 10
    assert text.count("and then we can") < 4


def test_budget_helper_leaves_translation_and_explicit_caps_alone(monkeypatch):
    from aivoice.config import LlmConfig
    from aivoice.stages import llm as llm_mod

    seen: list[int] = []

    class _Fake:
        def create_chat_completion(self, messages, **params):
            seen.append(params["max_tokens"])
            yield {"choices": [{"delta": {"content": "ok"}, "finish_reason": "stop"}]}

    rw = llm_mod.Rewriter(LlmConfig())
    rw._llm = _Fake()
    list(rw.stream("thanks a lot", mode="rewrite"))
    list(rw.stream("thanks a lot", mode="translate", target_language="Urdu"))
    list(rw.stream("thanks a lot", mode="rewrite", max_tokens=99))
    assert seen[0] == 17          # 3 words -> 3 * 3 + 8
    assert seen[1] == rw.cfg.max_tokens
    assert seen[2] == 99


def test_partial_viability_is_monotone_and_never_optimistic():
    """A partial that passes must imply the final passes - that is the proof."""
    from aivoice.stages.llm import partial_rewrite_is_viable

    source = (
        "so um basically we was going to the the shop yesterday and it cost "
        "too much money you know"
    )
    good = "We were going to the shop yesterday, and it cost too much money."
    words = good.split()
    seen = False
    for i in range(1, len(words) + 1):
        viable = partial_rewrite_is_viable(source, " ".join(words[:i]))
        if seen:
            assert viable, f"viability went backwards at {i} words"
        seen = seen or viable
    assert seen
    # An unrelated partial never passes, so the gate cannot speak a hallucination.
    assert not partial_rewrite_is_viable(source, "The weather is nice today and I like it.")


def test_qwen_fallback_prompt_formats_system_and_user():
    from aivoice.config import LlmConfig
    from aivoice.stages.llm import Rewriter

    messages = [
        {"role": "system", "content": "SYSTEM RULES"},
        {"role": "user", "content": "hello there"},
    ]
    prompt = Rewriter(LlmConfig())._qwen_prompt(messages)

    assert "SYSTEM RULES" in prompt
    assert "hello there" in prompt
    assert prompt.endswith("assistant\n")


def test_qwen_fallback_prompt_does_not_emit_gemma_tokens():
    from aivoice.config import LlmConfig
    from aivoice.stages.llm import Rewriter

    messages = [
        {"role": "system", "content": "SYSTEM RULES"},
        {"role": "user", "content": "hello there"},
    ]
    prompt = Rewriter(LlmConfig())._qwen_prompt(messages)

    assert "<start_of_turn>" not in prompt
    assert "<end_of_turn>" not in prompt


def test_clean_llm_text_handles_qwen_special_tokens():
    from aivoice.stages.llm import clean_llm_text

    raw = "assistant\nThe answer is 42<|im_end|>\n<|im_start|>assistant\nmore"
    out = clean_llm_text(raw)

    assert "The answer is 42" in out
    assert "<|im_start|>" not in out
    assert "<|im_end|>" not in out
