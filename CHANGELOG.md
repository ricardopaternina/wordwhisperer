# Changelog

## 1.0.0 — 2026-12-08

First public release.

- `voz_global.py`: system-wide dictation with one hotkey (`Ctrl+Ç`). It has three modes:
  - `ambos`: a quick tap toggles recording, holding works like a walkie-talkie;
  - `toggle`;
  - `mantener`.
- Text is pasted through the clipboard, so accents come out right. The previous clipboard content is restored afterwards.
- Send by voice: ending with *"enter"* or *"intro"* pastes the text and presses Enter.
- `dicta.py`: console mode (ENTER to record, ENTER to stop, then paste).
- Whisper large-v3 on the GPU with faster-whisper (`float16`, `beam_size=5`, VAD), with a warm-up at start.
- Personal vocabulary is read from `vocabulary.txt`, which is git-ignored; `vocabulary.example.txt` is the template.
- `install.ps1`: venv, libraries (including the CUDA DLLs) and model download in one step.
