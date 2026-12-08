"""Метрики и измерения: уровни, пик-фактор, SNR, ошибки RT60, замер времени."""
from __future__ import annotations

import math
import time
from typing import Any, Callable

import numpy as np
from scipy import signal


def db(x: float | np.ndarray, ref: float = 1.0) -> float | np.ndarray:
    """Амплитуда → децибелы относительно ``ref`` (защита от log(0))."""
    return 20 * np.log10(np.abs(x) / ref + 1e-12)


def peak_db(x: np.ndarray) -> float:
    """Пиковый уровень, дБFS."""
    return float(db(np.max(np.abs(x))))


def rms(x: np.ndarray) -> float:
    """Среднеквадратичное значение."""
    return float(np.sqrt(np.mean(np.square(x))))


def rms_db(x: np.ndarray) -> float:
    """Уровень RMS, дБFS."""
    return float(db(rms(x)))


def crest_factor(x: np.ndarray) -> float:
    """Пик-фактор: пик / RMS."""
    r = rms(x)
    return float(np.max(np.abs(x)) / r) if r > 0 else float("nan")


def clipped_samples(x: np.ndarray, threshold: float = 0.999) -> int:
    """Число отсчётов на полной шкале (|x| ≥ threshold)."""
    return int(np.sum(np.abs(x) >= threshold))


def snr_db(ref: np.ndarray, test: np.ndarray) -> float:
    """SNR относительно эталона: 10·lg(Σref² / Σ(test − ref)²)."""
    n = min(ref.size, test.size)
    err = test[:n] - ref[:n]
    return float(10 * np.log10(np.sum(ref[:n] ** 2) / (np.sum(err**2) + 1e-20)))


def bandwidth_hz(x: np.ndarray, fs: int, fraction: float = 0.95) -> float:
    """Частота, ниже которой сосредоточена доля ``fraction`` энергии спектра."""
    p = np.abs(np.fft.rfft(x)) ** 2
    c = np.cumsum(p) / p.sum()
    return float(np.fft.rfftfreq(x.size, 1 / fs)[int(np.searchsorted(c, fraction))])


def spectral_peaks(x: np.ndarray, fs: int, count: int = 5, min_db: float = -50.0) -> list[tuple[float, float]]:
    """Самые высокие пики амплитудного спектра (окно Ханна): список (частота Гц, уровень дБ)."""
    n = min(x.size, 1 << 16)
    w = signal.get_window("hann", n)
    mag = 2 * np.abs(np.fft.rfft(x[:n] * w)) / np.sum(w)
    lvl = db(mag)
    pk, _ = signal.find_peaks(lvl, height=min_db, distance=max(3, n // 400))
    order = pk[np.argsort(lvl[pk])[::-1]][:count]
    freqs = np.fft.rfftfreq(n, 1 / fs)
    return [(float(freqs[i]), float(lvl[i])) for i in sorted(order)]


def rt60_error(measured: float, set_value: float) -> tuple[float, float]:
    """Абсолютная (с) и относительная (%) ошибка измеренного RT60."""
    if math.isnan(measured):
        return float("nan"), float("nan")
    return measured - set_value, (measured - set_value) / set_value * 100.0


def timed(func: Callable[..., Any], *args: Any, repeats: int = 1, **kwargs: Any) -> tuple[Any, float]:
    """Вызывает функцию ``repeats`` раз; возвращает (результат, лучшее время в секундах)."""
    best, result = float("inf"), None
    for _ in range(max(1, repeats)):
        t0 = time.perf_counter()
        result = func(*args, **kwargs)
        best = min(best, time.perf_counter() - t0)
    return result, best
