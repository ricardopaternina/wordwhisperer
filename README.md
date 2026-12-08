# WordWhisperer

**Local voice dictation for Windows: press a hotkey, speak, and the text is pasted wherever your cursor is.** It works in any app, including AI chat boxes, Word, email and the browser. Transcription runs **Whisper large-v3 on your own NVIDIA GPU**.

**Your voice never leaves your computer.** There's no cloud, no account and no subscription.

It started as a replacement for Windows' built-in dictation (Win+H), which kept getting medical vocabulary wrong.

## ⚡ Install

You need Windows 10/11, Python 3.10+ and an NVIDIA GPU. A CPU also works, just slower (see Configuration).

```powershell
git clone https://github.com/ricardopaternina/wordwhisperer.git
cd wordwhisperer
powershell -ExecutionPolicy Bypass -File install.ps1
```

The installer creates an isolated `venv`, installs the libraries and downloads the model (~3 GB) to `models/large-v3`. Everything stays inside the folder: delete the folder and it's uninstalled.

Then double-click **`VOZ_GLOBAL.bat`** and wait for `DICTADO GLOBAL ACTIVO`. You can minimize the window.

## 🚀 What you get

- **One global hotkey (`Ctrl+Ç`).** It works in any window, because it hooks the keyboard at the system level rather than inside one app. `Ç` on its own still types `ç`.
- **Tap or hold, same key:**
  - a **quick tap** starts recording and a second tap stops it;
  - **holding** the key works like a walkie-talkie: recording stops when you let go.
- **Paste with correct accents.** The text goes through the clipboard and is pasted with `Ctrl+V`, so accented characters come out right. Your previous clipboard content is put back afterwards.
- **Send by voice.** End with *"enter"* or *"intro"* and the text is pasted and **Enter** is pressed, so you can submit a prompt without touching the keyboard. The send word itself is not typed.
- **Your own vocabulary.** Words in `vocabulary.txt` are passed to Whisper as a hint, so medical terms and proper names are recognised far more reliably.
- **Audio cues:** a high beep when recording starts, a low beep when it stops.

## 🎯 How it works (and what it won't do)

1. `keyboard` catches `Ctrl+Ç` system-wide and suppresses only that combination.
2. `sounddevice` records the microphone at 16 kHz mono.
3. `faster-whisper` transcribes on the GPU (`float16`, `beam_size=5`, with VAD to drop silences).
4. The text is copied to the clipboard and pasted into the active window, and your clipboard is restored.

It won't:

- run hidden: the console window must stay open, on purpose, so you always know it's listening;
- listen continuously: it records only while you ask it to;
- send anything anywhere: there are no network calls after the model download.

On an RTX 5070 Ti Laptop it takes **about 0.9 s to transcribe 5 s of audio** (≈5.5× real time) once warm. On start-up it runs one silent transcription so your first real dictation is already fast.

## 📂 Two ways to use it

| Launcher | Script | How |
|---|---|---|
| `VOZ_GLOBAL.bat` | `voz_global.py` | **Main.** Global hotkey in any app, auto-paste. `Ctrl+Shift+Q` quits. |
| `DICTAR.bat` | `dicta.py` | Simple console mode: ENTER to record, ENTER to stop, then `Ctrl+V`. |

`test_gpu.py` checks that the GPU works and measures transcription speed.

## 🔧 Configuration

Settings live at the top of each script, in the `CONFIGURACIÓN` block (comments are in Spanish):

```python
LANGUAGE = "es"              # Whisper language code: "en", "fr", ...
HOTKEY = "ctrl+ç"            # any combination the keyboard library understands
EXIT_HOTKEY = "ctrl+shift+q"
MODO = "ambos"               # "ambos" (tap + hold) | "toggle" | "mantener" (hold)
UMBRAL_HOLD = 0.4            # seconds separating a tap from a hold
AUTO_ENVIAR = True           # send-by-voice on/off
SEND_WORDS = ["enter", "intro"]
DEVICE = "cuda"              # "cpu" without an NVIDIA GPU...
COMPUTE_TYPE = "float16"     # ...and then "int8"
```

**Vocabulary:** copy `vocabulary.example.txt` to `vocabulary.txt` and add the words that come out wrong. Restart the program after editing it. `vocabulary.txt` is git-ignored, so your names and terms stay private.

**Other keyboard layouts:** `Ç` is on Spanish and Catalan keyboards. On other layouts, change `HOTKEY` and also the release key `"ç"` in the `on_release_key(...)` calls.

## 📦 Manual setup (what install.ps1 does)

```powershell
python -m venv venv
.\venv\Scripts\python.exe -m pip install -r requirements.txt
.\venv\Scripts\python.exe -c "from huggingface_hub import snapshot_download; snapshot_download('Systran/faster-whisper-large-v3', local_dir='models/large-v3')"
.\venv\Scripts\python.exe voz_global.py
```

> The `nvidia-*` packages in `requirements.txt` bring the CUDA libraries (cuBLAS, cuDNN) into the `venv`, so you don't need a system-wide CUDA install. The scripts register those DLLs before loading the model.

## 📊 Example output

The console window when `VOZ_GLOBAL.bat` starts (the messages are in Spanish):

```
Cargando modelo large-v3 en GPU...
Calentando la GPU (un momento)...
============================================================
  DICTADO GLOBAL ACTIVO  ·  modo: ambos
  TOQUE = dictado largo (toca otra vez para enviar)  ·  MANTENER = walkie-talkie
  (Ctrl+Shift+Q para salir)
  Deja esta ventana abierta (puedes minimizarla).
============================================================
```

After that, the window stays quiet: your dictated text appears in whatever app has the cursor.

`test_gpu.py` prints the warm-up time and two warm runs on 5 s of audio. On an RTX 5070 Ti Laptop each warm run takes about 0.9 s.

## 🏗 Architecture

```
wordwhisperer/
├── voz_global.py           # global hotkey dictation (main)
├── dicta.py                # console dictation
├── test_gpu.py             # GPU check + speed test
├── VOZ_GLOBAL.bat          # launcher (pin it to Start)
├── DICTAR.bat              # launcher
├── install.ps1             # venv + libraries + model
├── requirements.txt
├── CHANGELOG.md
├── vocabulary.example.txt  # template for your vocabulary.txt
├── venv/                   # created by install.ps1 (git-ignored)
└── models/large-v3/        # created by install.ps1 (git-ignored)
```

No Docker, on purpose. Dictation needs the microphone and a system-wide keyboard hook, which is exactly what a container shuts out. A `venv` is enough isolation.

## 🔒 Privacy

Audio is held in memory only while it is being transcribed and is never written to disk. Transcription runs on your machine with an open model. Nothing is uploaded and there is no telemetry. Your personal vocabulary (`vocabulary.txt`), the model and the `venv` are all git-ignored.

## ⚠️ Known limitations

- The `keyboard` library hooks the keyboard globally; a Windows update can occasionally break it. It works without admin rights on Windows 11.
- If a dictation genuinely ends with the word "enter" or "intro", it will be taken as the send command. Set `AUTO_ENVIAR = False` to avoid that.
- Not tested with heavy background noise or a distant microphone.

## 🙏 Credits

- [OpenAI Whisper](https://github.com/openai/whisper) (MIT): the speech model.
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper) by SYSTRAN (MIT): the CTranslate2 inference engine and the converted `large-v3` weights.
- [keyboard](https://github.com/boppreh/keyboard), [sounddevice](https://github.com/spatialaudio/python-sounddevice) and [pyperclip](https://github.com/asweigart/pyperclip).
- If you need a cross-platform tool with a settings GUI, have a look at [whisper-writer](https://github.com/savbell/whisper-writer).

## 📄 License

MIT License. See [LICENSE](LICENSE).
