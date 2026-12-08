# -*- coding: utf-8 -*-
"""Mide la velocidad de la GPU en caliente (tras el warm-up)."""
import os
import time

_base = os.path.join(os.path.dirname(__file__), "venv", "Lib", "site-packages", "nvidia")
for _sub in ("cublas", "cudnn", "cuda_nvrtc"):
    _p = os.path.join(_base, _sub, "bin")
    if os.path.isdir(_p):
        os.add_dll_directory(_p)

import numpy as np
from faster_whisper import WhisperModel

MODEL_DIR = os.path.join(os.path.dirname(__file__), "models", "large-v3")

print("Cargando en GPU...")
m = WhisperModel(MODEL_DIR, device="cuda", compute_type="float16")

# 5 segundos de audio de prueba
audio = (np.random.randn(16000 * 5).astype(np.float32)) * 0.01

print("Warm-up (primera vez, lenta)...")
t0 = time.time()
list(m.transcribe(audio, language="es", beam_size=5)[0])
print(f"   warm-up: {time.time()-t0:.2f} s")

for i in (1, 2):
    t0 = time.time()
    list(m.transcribe(audio, language="es", beam_size=5)[0])
    print(f"EN CALIENTE #{i}: {time.time()-t0:.2f} s para 5 s de audio")
