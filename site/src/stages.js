export const STAGES = [
  {
    id: "denoise",
    name: "Denoise",
    tag: "Spectral gate",
    latency: "~1 ms",
    output: "Clean 16 kHz speech",
    color: "#0b5c43",
    detail:
      "A numpy spectral gate removes fan, hiss and room tone before any model hears the audio. It costs about a millisecond and keeps the words intact.",
  },
  {
    id: "transcribe",
    name: "Transcribe",
    tag: "faster-whisper tiny · INT8",
    latency: "p50 1.2 s",
    output: "Raw transcript",
    color: "#083d2a",
    detail:
      "Whisper tiny transcribes with beam 1 and a prompt biased toward your glossary, so the decoder already leans toward the names, products and acronyms your team actually uses.",
  },
  {
    id: "guard",
    name: "Guard",
    tag: "Fast-skip decision",
    latency: "~5 ms",
    output: "Fillers dropped · short replies skip the LLM",
    color: "#8a6b2f",
    detail:
      "A 5 ms decision drops filler and lets short, already-correct replies go straight to speech. The language model only runs when a turn needs rewriting or translation.",
  },
  {
    id: "glossary",
    name: "Rewrite",
    tag: "Repair · mask · LLM",
    latency: "p50 1.8 s",
    output: "Checked rewrite or translation",
    color: "#a4492a",
    detail:
      "Near-miss spellings are repaired, then names, prices and times are masked before Qwen 2.5 1.5B sees the text. If the model drops a mask, the rewrite is rejected and the corrected transcript is spoken instead.",
  },
  {
    id: "speak",
    name: "Speak",
    tag: "Piper medium · clause by clause",
    latency: "148 ms first clause",
    output: "AI_Clean_Mic virtual microphone",
    color: "#b08900",
    detail:
      "Piper synthesizes the first clause first and streams the rest, so the call hears you begin while the sentence is still being produced. Output lands on a virtual microphone any app can select.",
  },
];
