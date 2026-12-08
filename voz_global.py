# -*- coding: utf-8 -*-
"""
voz_global.py — Dictado por voz GLOBAL con hotkey de sistema
============================================================
Proceso residente. Funciona en CUALQUIER app: chat de Claude Code, Word,
navegador, etc. — porque trabaja a nivel de Windows, no dentro de VS Code.

  Modo "ambos" (por defecto): toque rápido de Ctrl+Ç = empieza (otro toque envía);
                              mantener Ctrl+Ç = walkie-talkie (suelta para enviar).
  Modos "toggle" y "mantener" disponibles por separado (cambia MODO abajo).
  Ctrl+Shift+Q -> salir.

NOTA: solo la COMBINACIÓN Ctrl+Ç dispara el dictado. La tecla Ç sola sigue
escribiendo "ç" con normalidad (catalán, etc.). Cambia HOTKEY abajo para otra.

Todo local, en tu GPU NVIDIA. Tu voz no sale del equipo.
"""
import os
import re
import time
import threading
import winsound

# --- DLLs CUDA del venv (deben registrarse ANTES de importar faster_whisper) ---
_nvidia = os.path.join(os.path.dirname(__file__), "venv", "Lib", "site-packages", "nvidia")
for _sub in ("cublas", "cudnn", "cuda_nvrtc"):
    _p = os.path.join(_nvidia, _sub, "bin")
    if os.path.isdir(_p):
        os.add_dll_directory(_p)

import numpy as np
import sounddevice as sd
import pyperclip
import keyboard
from faster_whisper import WhisperModel

# ===================== CONFIGURACIÓN (edítala a tu gusto) =====================
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models", "large-v3")
LANGUAGE = "es"
SAMPLERATE = 16000
BEAM_SIZE = 5
DEVICE = "cuda"            # GPU NVIDIA ("cpu" + COMPUTE_TYPE "int8" si no tienes)
COMPUTE_TYPE = "float16"

HOTKEY = "ctrl+ç"            # combinación para empezar/parar (la Ç sola sigue escribiendo)
EXIT_HOTKEY = "ctrl+shift+q"  # salir del programa

# Modo de grabación:
#   "ambos"    = INTELIGENTE (recomendado): toque rápido de Ctrl+Ç = toggle (otro toque para
#                enviar); mantener Ctrl+Ç pulsado = walkie-talkie (suelta para enviar).
#   "toggle"   = solo toque (pulsa para empezar, pulsa para parar)
#   "mantener" = solo walkie-talkie (mantén y suelta)
MODO = "ambos"
UMBRAL_HOLD = 0.4   # segundos: soltar antes = TOQUE (toggle); después = MANTENER (walkie-talkie)

# Si terminas de hablar diciendo una de estas palabras, el dictado se ENVÍA solo
# (pulsa Enter) y la palabra NO se escribe. Para mandar el prompt sin tocar el teclado.
AUTO_ENVIAR = True
SEND_WORDS = ["enter", "intro"]

# Vocabulario que Whisper usa como "pista" (mejora el acierto médico).
# Se lee de vocabulary.txt (el tuyo, no se sube a git) o, si no existe,
# de vocabulary.example.txt. Edítalo y reinicia.
def _load_vocabulary():
    here = os.path.dirname(__file__)
    for name in ("vocabulary.txt", "vocabulary.example.txt"):
        path = os.path.join(here, name)
        if os.path.exists(path):
            with open(path, encoding="utf-8") as f:
                return " ".join(f.read().split())
    return None

INITIAL_PROMPT = _load_vocabulary()
# =============================================================================

_state = {"recording": False, "frames": [], "stream": None,
          "press_time": 0.0, "armed_toggle": False, "pending": False}


def _beep(start):
    """Pitido de feedback: agudo al empezar, grave al parar."""
    winsound.Beep(880 if start else 440, 120)


def _start_rec():
    """Empieza a grabar (si no lo está ya)."""
    if _state["recording"]:
        return
    _state["frames"] = []

    def _cb(indata, frames, t, status):
        if _state["recording"]:
            _state["frames"].append(indata.copy())

    stream = sd.InputStream(samplerate=SAMPLERATE, channels=1,
                            dtype="float32", callback=_cb)
    stream.start()
    _state["stream"] = stream
    _state["recording"] = True
    _beep(True)


def _stop_rec():
    """Para de grabar (si estaba grabando), transcribe y pega."""
    if not _state["recording"]:
        return
    _state["recording"] = False
    stream = _state.get("stream")
    if stream:
        stream.stop()
        stream.close()
        _state["stream"] = None
    _beep(False)
    frames = _state["frames"]
    if frames:
        # Transcribir en un hilo aparte para no congelar el teclado.
        threading.Thread(target=_process, args=(frames,), daemon=True).start()


def _on_hotkey():
    """Modo TOGGLE: alterna grabar/parar con cada pulsación."""
    if not _state["recording"]:
        _start_rec()
    else:
        _stop_rec()


def _press_hibrido():
    """Modo AMBOS: al pulsar Ctrl+Ç. Decide toque vs mantener al soltar."""
    if not _state["recording"]:
        _start_rec()
        _state["press_time"] = time.time()
        _state["armed_toggle"] = False
        _state["pending"] = True
    elif _state["armed_toggle"]:
        # Segundo toque tras un toque corto -> parar y enviar.
        _stop_rec()
        _state["armed_toggle"] = False
        _state["pending"] = False


def _release_hibrido(e):
    """Modo AMBOS: al soltar la Ç. Toque corto = sigue grabando; mantenido = para."""
    if _state["recording"] and _state["pending"]:
        _state["pending"] = False
        if (time.time() - _state["press_time"]) >= UMBRAL_HOLD:
            _stop_rec()                    # fue MANTENER -> enviar al soltar
        else:
            _state["armed_toggle"] = True  # fue TOQUE -> seguir grabando (toggle)


def _process(frames):
    audio = np.concatenate(frames, axis=0).flatten()
    segments, info = MODEL.transcribe(
        audio, language=LANGUAGE, beam_size=BEAM_SIZE,
        initial_prompt=INITIAL_PROMPT, vad_filter=True,
    )
    text = "".join(s.text for s in segments).strip()
    if not text:
        return

    # ¿El dictado termina con una palabra de envío ("enter")? -> quitarla y, tras
    # pegar, pulsar Enter para mandar el prompt sin tocar el teclado.
    enviar = False
    if AUTO_ENVIAR and SEND_WORDS:
        patron = r"[\s.,;:!?¡¿]*(" + "|".join(SEND_WORDS) + r")[\s.,;:!?¡¿]*$"
        m = re.search(patron, text, re.IGNORECASE)
        if m:
            text = text[:m.start()].rstrip(" .,;:!?¡¿\n\t")
            enviar = True

    # Guardar el portapapeles actual, pegar el dictado y restaurarlo después
    # (igual que hacen Superwhisper/LocalFlow: no te pisa lo que tenías copiado).
    try:
        prev = pyperclip.paste()
    except Exception:
        prev = None
    if text:
        pyperclip.copy(text)
        time.sleep(0.05)
        keyboard.send("ctrl+v")
    if enviar:
        time.sleep(0.12)
        keyboard.send("enter")
    if prev is not None:
        time.sleep(0.25)
        try:
            pyperclip.copy(prev)
        except Exception:
            pass


print("Cargando modelo large-v3 en GPU...")
MODEL = WhisperModel(MODEL_DIR, device=DEVICE, compute_type=COMPUTE_TYPE)
print("Calentando la GPU (un momento)...")
list(MODEL.transcribe(np.zeros(SAMPLERATE, dtype=np.float32), language=LANGUAGE)[0])

try:
    if MODO == "ambos":
        keyboard.add_hotkey(HOTKEY, _press_hibrido, suppress=True)
        keyboard.on_release_key("ç", _release_hibrido)
        _modo_txt = "TOQUE = dictado largo (toca otra vez para enviar)  ·  MANTENER = walkie-talkie"
    elif MODO == "mantener":
        keyboard.add_hotkey(HOTKEY, _start_rec, suppress=True)
        keyboard.on_release_key("ç", lambda e: _stop_rec())
        _modo_txt = "MANTÉN  Ctrl+Ç  mientras hablas y SUELTA para enviar"
    else:
        keyboard.add_hotkey(HOTKEY, _on_hotkey, suppress=True)
        _modo_txt = "pulsa  Ctrl+Ç  para hablar y otra vez para parar"
    _hotkey_ok = True
except Exception as e:
    _hotkey_ok = False
    print(f"\n[!] No pude registrar la tecla '{HOTKEY}': {e}")
    print("    Quizá tu teclado nombra la Ç distinto. Lo ajustamos con su scancode.")

keyboard.add_hotkey(EXIT_HOTKEY, lambda: os._exit(0))

print("=" * 60)
if _hotkey_ok:
    print(f"  DICTADO GLOBAL ACTIVO  ·  modo: {MODO}")
    print(f"  {_modo_txt}")
    print("  (Ctrl+Shift+Q para salir)")
else:
    print("  Modelo listo, pero la tecla Ç no se registró (ver aviso arriba)")
print("  Deja esta ventana abierta (puedes minimizarla).")
print("=" * 60)
keyboard.wait()
