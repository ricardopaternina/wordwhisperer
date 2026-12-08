# -*- coding: utf-8 -*-
"""
dicta.py — Dictado por voz local con faster-whisper (modelo large-v3)
=====================================================================
Todo corre en local, en tu GPU NVIDIA, sin enviar tu voz a internet.

Flujo:
  1. Carga el modelo large-v3 una sola vez.
  2. Pulsas ENTER -> graba tu micrófono.
  3. Pulsas ENTER otra vez -> para, transcribe y COPIA el texto al portapapeles.
  4. Pegas con Ctrl+V donde quieras (Claude Code, Word, navegador, email...).

Para salir: escribe 'q' y ENTER.
"""

import os
import sys
import numpy as np
import sounddevice as sd
import pyperclip

# --- GPU: registrar las DLLs de CUDA (cuBLAS, cuDNN) que viven en el venv ---
# En Windows hay que indicar dónde están ANTES de importar faster_whisper.
_nvidia = os.path.join(os.path.dirname(__file__), "venv", "Lib", "site-packages", "nvidia")
for _sub in ("cublas", "cudnn", "cuda_nvrtc"):
    _p = os.path.join(_nvidia, _sub, "bin")
    if os.path.isdir(_p):
        os.add_dll_directory(_p)

from faster_whisper import WhisperModel

# ===================== CONFIGURACIÓN (edítala a tu gusto) =====================

# Carpeta del modelo (la crea install.ps1).
MODEL_DIR = os.path.join(os.path.dirname(__file__), "models", "large-v3")

# Idioma fijo: evita que Whisper "adivine" mal. "es" = español.
LANGUAGE = "es"

# Whisper trabaja a 16 kHz mono. No lo cambies salvo que sepas lo que haces.
SAMPLERATE = 16000

# beam_size: 5 = máxima calidad. En GPU es rápido, así que lo dejamos en 5.
BEAM_SIZE = 5

# Dónde corre el cálculo. "cuda" = GPU NVIDIA (rápido). "cpu" = sin GPU (lento).
DEVICE = "cuda"
# float16 es lo óptimo en GPU. Si alguna vez vuelves a CPU, usa "int8".
COMPUTE_TYPE = "float16"

# initial_prompt: tu vocabulario. Whisper lo usa como "pista" para acertar
# términos médicos y nombres propios (lo que fallaba en Win+H).
# Se lee de vocabulary.txt (el tuyo, no se sube a git) o, si no existe,
# de vocabulary.example.txt. AÑADE ahí las palabras que se transcriban mal.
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


def main():
    # --- Comprobar que el modelo está descargado ---
    if not os.path.exists(os.path.join(MODEL_DIR, "model.bin")):
        print("ERROR: no encuentro el modelo en:")
        print("   " + MODEL_DIR)
        print("\nDescárgalo primero (ver instrucciones) y vuelve a ejecutar.")
        input("\nPulsa ENTER para cerrar.")
        sys.exit(1)

    print(f"Cargando modelo large-v3 en {DEVICE} (la primera carga tarda unos segundos)...")
    model = WhisperModel(MODEL_DIR, device=DEVICE, compute_type=COMPUTE_TYPE)

    # Warm-up: la primera inferencia "en frío" compila los kernels CUDA y es lenta.
    # La hacemos aquí con audio mudo para que TU primera dictada ya salga rápida.
    print("Calentando la GPU (un momento)...")
    list(model.transcribe(np.zeros(16000, dtype=np.float32), language=LANGUAGE)[0])
    print("Modelo listo.\n")

    print("=" * 55)
    print("  DICTADO WHISPER  ·  large-v3  ·  100% local")
    print("=" * 55)

    while True:
        cmd = input("\nENTER para dictar  |  'q' + ENTER para salir: ").strip().lower()
        if cmd == "q":
            print("Hasta luego.")
            break

        audio = grabar()
        if audio is None or len(audio) == 0:
            print("(no se grabó audio, inténtalo de nuevo)")
            continue

        print("Transcribiendo...")
        texto = transcribir(model, audio)

        if not texto:
            print("(no se entendió nada, prueba de nuevo)")
            continue

        print("\n--------- TEXTO ---------")
        print(texto)
        print("-------------------------")
        pyperclip.copy(texto)
        print(">> Copiado al portapapeles. Pega con Ctrl+V donde quieras.")


def grabar():
    """Graba del micrófono hasta que el usuario pulse ENTER."""
    frames = []

    def callback(indata, frame_count, time_info, status):
        # Este callback corre en un hilo aparte y va acumulando el audio.
        frames.append(indata.copy())

    with sd.InputStream(samplerate=SAMPLERATE, channels=1,
                        dtype="float32", callback=callback):
        input("   [ Grabando... habla y pulsa ENTER para parar ] ")

    if not frames:
        return None
    # Unimos todos los trozos en un único array mono 1D.
    return np.concatenate(frames, axis=0).flatten()


def transcribir(model, audio):
    """Pasa el audio por Whisper y devuelve el texto."""
    segments, info = model.transcribe(
        audio,
        language=LANGUAGE,
        beam_size=BEAM_SIZE,
        initial_prompt=INITIAL_PROMPT,
        vad_filter=True,        # quita silencios: más rápido y limpio
    )
    return "".join(seg.text for seg in segments).strip()


if __name__ == "__main__":
    main()
