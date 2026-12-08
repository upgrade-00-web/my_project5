"""Синтез «сухих» тестовых сигналов: модель речи, щипковая струна, шумовой импульс.

Запуск ``python synth.py`` создаёт каталог ``sounds/`` с тремя WAV-файлами (16 кГц, 16 бит).
Генераторы случайных чисел инициализируются фиксированными seed — результат воспроизводим.
"""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np
from scipy import signal

from audioio import write_wav

FS = 16000


def _resonator(x: np.ndarray, fs: int, freq: float, bw: float) -> np.ndarray:
    """Цифровой резонатор 2-го порядка (формантный фильтр, схема Клатта)."""
    c = -math.exp(-2 * math.pi * bw / fs)
    b = 2 * math.exp(-math.pi * bw / fs) * math.cos(2 * math.pi * freq / fs)
    return signal.lfilter([1 - b - c], [1, -b, -c], x)


def _voiced(fs: int, dur: float, f0_a: float, f0_b: float, formants: list[tuple[float, float]]) -> np.ndarray:
    """Гласный звук: гармонический источник с плавающим F0, пропущенный через форманты."""
    n = int(dur * fs)
    f0 = np.linspace(f0_a, f0_b, n)
    phase = np.cumsum(2 * math.pi * f0 / fs)
    src = np.zeros(n)
    for k in range(1, int(4000 / max(f0_a, f0_b))):
        src += np.sin(k * phase) / k**1.2
    y = src
    for f, bw in formants:
        y = _resonator(y, fs, f, bw)
    env = np.hanning(n) ** 0.5
    return y / np.max(np.abs(y)) * env


def _burst(rng: np.random.Generator, fs: int, dur: float, hp: float) -> np.ndarray:
    """Шумовой фрикативный/взрывной звук с плавными краями."""
    n = int(dur * fs)
    sos = signal.butter(4, hp, btype="highpass", fs=fs, output="sos")
    y = signal.sosfilt(sos, rng.standard_normal(n))
    return 0.35 * y / np.max(np.abs(y)) * np.hanning(n)


def speech_model(fs: int = FS, seed: int = 11) -> np.ndarray:
    """Модель речи: пять слогов «согласный + гласный» с паузами (≈ 5,6 с)."""
    rng = np.random.default_rng(seed)
    vowels = {"a": [(730, 80), (1090, 90), (2440, 120)], "i": [(270, 60), (2290, 100), (3010, 120)],
              "u": [(300, 60), (870, 80), (2240, 120)], "o": [(570, 70), (840, 80), (2410, 120)]}
    plan = [("a", 0.35, 120, 110, 0.12), ("i", 0.30, 130, 150, 0.01), ("u", 0.40, 110, 95, 0.10),
            ("o", 0.45, 140, 120, 0.08), ("a", 0.50, 125, 100, 0.12)]
    pauses = [0.25, 0.20, 0.30, 0.25]
    parts = [np.zeros(int(0.15 * fs))]
    for i, (v, d, fa, fb, cons) in enumerate(plan):
        parts.append(_burst(rng, fs, cons, 3000 if i % 2 == 0 else 1500))
        parts.append(_voiced(fs, d, fa, fb, vowels[v]))
        parts.append(np.zeros(int((pauses[i] if i < len(pauses) else 0.6) * fs)))
    x = np.concatenate(parts) + 2e-4 * rng.standard_normal(sum(p.size for p in parts))
    return 0.7 * x / np.max(np.abs(x))


def plucked_string(fs: int = FS, seed: int = 12) -> np.ndarray:
    """Щипковая струна (алгоритм Карплюса — Страсса), шесть нот (≈ 4,5 с)."""
    rng = np.random.default_rng(seed)
    notes = [(0.00, 196.0), (0.55, 247.0), (1.10, 294.0), (1.65, 392.0), (2.20, 330.0), (2.90, 262.0)]
    total = int(4.6 * fs)
    out = np.zeros(total)
    g = 0.997
    for start, f in notes:
        n_delay = int(round(fs / f))
        a = np.zeros(n_delay + 2)
        a[0], a[n_delay], a[n_delay + 1] = 1.0, -g / 2, -g / 2
        exc = np.zeros(int(1.6 * fs))
        exc[:n_delay] = np.convolve(rng.standard_normal(n_delay), np.ones(3) / 3, mode="same")
        tone = signal.lfilter([1.0], a, exc)
        i0 = int(start * fs)
        m = min(tone.size, total - i0)
        out[i0:i0 + m] += tone[:m]
    return 0.7 * out / np.max(np.abs(out))


def noise_burst(fs: int = FS, seed: int = 13, dur: float = 1.0, tail: float = 0.5) -> np.ndarray:
    """Шумовой импульс (полоса до 6 кГц) длительностью ``dur`` и тишина ``tail`` после него."""
    rng = np.random.default_rng(seed)
    n = int(dur * fs)
    sos = signal.butter(6, 6000, btype="lowpass", fs=fs, output="sos")
    y = signal.sosfiltfilt(sos, rng.standard_normal(n))
    ramp = int(0.005 * fs)
    env = np.ones(n)
    env[:ramp], env[-ramp:] = np.linspace(0, 1, ramp), np.linspace(1, 0, ramp)
    y = y * env
    return np.concatenate([0.7 * y / np.max(np.abs(y)), np.zeros(int(tail * fs))])


GENERATORS = {"dry_speech": speech_model, "dry_guitar": plucked_string, "dry_noise": noise_burst}


def make_dry(name: str, fs: int = FS) -> np.ndarray:
    """Возвращает сухой сигнал по имени (dry_speech, dry_guitar, dry_noise)."""
    return GENERATORS[name](fs)


def main() -> None:
    """Создаёт sounds/dry_speech.wav, dry_guitar.wav, dry_noise.wav."""
    out = Path(__file__).parent / "sounds"
    for name, gen in GENERATORS.items():
        x = gen(FS)
        write_wav(out / f"{name}.wav", FS, x)
        print(f"{name}.wav: {x.size / FS:.2f} с, пик {np.max(np.abs(x)):.3f}")


if __name__ == "__main__":
    main()
