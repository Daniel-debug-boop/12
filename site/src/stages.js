export const STAGES = [
  {
    id: "denoise",
    name: "Denoise",
    tag: "Spectral gate",
    latency: "~1 ms",
    output: "Clean 16 kHz speech",
    color: "#22d3ee",
    detail:
      "A numpy spectral gate removes fan, hiss and room tone before any model hears the audio. It costs about a millisecond, runs on the CPU and keeps the words intact.",
  },
  {
    id: "transcribe",
    name: "Transcribe",
    tag: "faster-whisper tiny · INT8",
    latency: "p50 1.2 s",
    output: "Raw transcript",
    color: "#38bdf8",
    detail:
      "Whisper tiny transcribes with beam 1 and a prompt biased toward your glossary, so the decoder already leans toward the names, products and acronyms your team actually uses.",
  },
  {
    id: "guard",
    name: "Guard",
    tag: "Fast-skip decision",
    latency: "~5 ms",
    output: "Fillers dropped · short replies skip the LLM",
    color: "#a3e635",
    detail:
      "A 5 ms decision drops filler and lets short, already-correct replies go straight to speech. The expensive language model only runs when a turn actually needs rewriting or translation.",
  },
  {
    id: "glossary",
    name: "Glossary + LLM",
    tag: "Repair · mask · rewrite",
    latency: "p50 1.8 s",
    output: "Checked rewrite or translation",
    color: "#a78bfa",
    detail:
      "Near-miss spellings are repaired, then names, prices and times are masked as tokens before Gemma 3 1B sees the text. If the model drops a mask, the rewrite is rejected and the corrected transcript is spoken instead.",
  },
  {
    id: "speak",
    name: "Speak",
    tag: "Piper medium · clause by clause",
    latency: "148 ms first clause",
    output: "AI_Clean_Mic virtual microphone",
    color: "#34d399",
    detail:
      "Piper synthesizes the first clause first and streams the rest, so the call hears you begin while the sentence is still being produced. Output lands on a virtual microphone any app can select.",
  },
];
