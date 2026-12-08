"""Алгоритмы варианта 11: реверберация свёрткой с синтетической ИХ и оценка RT60 по Шрёдеру.

RT60 — время, за которое уровень энергии затухающего звука падает на 60 дБ.
Для ИХ вида ``h[n] = w[n]·exp(−3·ln10·t / RT60)`` (w — белый шум) амплитуда падает в 1000 раз
(−60 дБ) ровно за RT60 секунд.
"""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np
from scipy import signal

from errors import ParameterError

LN10 = math.log(10.0)
OCTAVE_CENTERS: tuple[int, ...] = (125, 250, 500, 1000, 2000, 4000)

# диапазоны подгонки прямой по кривой спада, дБ: (верх, низ)
FIT_RANGES: dict[str, tuple[float, float]] = {
    "edt": (0.0, -10.0),   # время раннего спада
    "t20": (-5.0, -25.0),  # по участку −5…−25 дБ
    "t30": (-5.0, -35.0),  # по участку −5…−35 дБ
}


# ------------------------------------------------------------------ синтез ИХ
def _check_ir_args(fs: int, rt60: float, direct: float, length_factor: float) -> None:
    """Проверка параметров синтеза импульсной характеристики."""
    if fs <= 0:
        raise ParameterError("частота дискретизации должна быть > 0")
    if not 0.05 <= rt60 <= 20.0:
        raise ParameterError(f"RT60 должно лежать в диапазоне 0,05…20 с, получено {rt60}")
    if direct < 0:
        raise ParameterError("амплитуда прямого звука должна быть ≥ 0")
    if length_factor < 1.0:
        raise ParameterError("длина ИХ должна быть не меньше RT60 (length_factor ≥ 1)")


def synth_ir(fs: int, rt60: float, seed: int = 19, direct: float = 4.0,
             length_factor: float = 1.5) -> np.ndarray:
    """Синтетическая ИХ помещения: шум с экспоненциальной огибающей и прямым звуком.

    :param rt60: заданное время реверберации, с.
    :param direct: амплитуда прямого звука (σ шума в начале хвоста равно 1).
    :param length_factor: длина ИХ в долях RT60 (1,5 → затухание до −90 дБ).
    """
    _check_ir_args(fs, rt60, direct, length_factor)
    n = max(2, int(round(length_factor * rt60 * fs)))
    t = np.arange(n) / fs
    h = np.random.default_rng(seed).standard_normal(n) * np.exp(-3 * LN10 * t / rt60)
    h[0] = direct
    return h


def octave_sos(fs: int, fc: float, order: int = 4) -> np.ndarray:
    """Октавный полосовой фильтр Баттерворта (границы fc/√2 … fc·√2), секции 2-го порядка."""
    lo, hi = fc / math.sqrt(2), fc * math.sqrt(2)
    if hi >= fs / 2:
        raise ParameterError(
            f"верхняя граница полосы {hi:.0f} Гц не ниже частоты Найквиста {fs / 2:.0f} Гц")
    return signal.butter(order, [lo, hi], btype="bandpass", fs=fs, output="sos")


def synth_ir_banded(fs: int, rt60_bands: Sequence[float], seed: int = 19, direct: float = 4.0,
                    length_factor: float = 1.5,
                    centers: Sequence[int] = OCTAVE_CENTERS) -> np.ndarray:
    """ИХ с собственным RT60 в каждой октавной полосе (на высоких частотах звук затухает быстрее)."""
    if len(rt60_bands) != len(centers):
        raise ParameterError(f"нужно {len(centers)} значений RT60 по числу полос {tuple(centers)}")
    for r in rt60_bands:
        _check_ir_args(fs, r, direct, length_factor)
    n = int(round(length_factor * max(rt60_bands) * fs))
    t = np.arange(n) / fs
    white = np.random.default_rng(seed).standard_normal(n)
    h = np.zeros(n)
    for fc, rt in zip(centers, rt60_bands):
        band = signal.sosfilt(octave_sos(fs, fc), white)
        band /= band.std()  # одинаковый начальный уровень во всех полосах
        h += band * np.exp(-3 * LN10 * t / rt)
    h[0] += direct
    return h


# ----------------------------------------------------------------- реверберация
def reverberate(x: np.ndarray, h: np.ndarray, mix: float = 1.0, match_peak: bool = True,
                long_signal: bool = False) -> np.ndarray:
    """Реверберация свёрткой: ``y = (1−mix)·x + mix·(x * h)``.

    Длина результата ``len(x) + len(h) − 1``. ``long_signal`` включает блочную свёртку
    (oaconvolve) для длинных записей. При ``match_peak`` пик результата приводится к пику входа.
    """
    if not 0.0 <= mix <= 1.0:
        raise ParameterError("доля эффекта mix должна лежать в диапазоне 0…1")
    if x.size == 0 or h.size == 0:
        raise ParameterError("сигнал и импульсная характеристика не должны быть пустыми")
    conv = signal.oaconvolve if long_signal else signal.fftconvolve
    wet = conv(x, h)
    y = (1.0 - mix) * np.pad(x, (0, wet.size - x.size)) + mix * wet
    if match_peak:
        peak = float(np.max(np.abs(y)))
        if peak > 0:
            y *= float(np.max(np.abs(x))) / peak
    return y


def add_noise_snr(x: np.ndarray, snr_db: float, seed: int = 19) -> np.ndarray:
    """Добавляет белый гауссов шум так, чтобы отношение сигнал/шум равнялось ``snr_db``."""
    power = float(np.mean(x**2))
    sigma = math.sqrt(power / 10 ** (snr_db / 10))
    return x + np.random.default_rng(seed).normal(0.0, sigma, x.size)


# ---------------------------------------------------------- кривая Шрёдера и RT60
def schroeder_edc(h: np.ndarray, fs: int, noise_comp: bool = True, smooth_ms: float = 5.0,
                  margin_db: float = 3.0) -> tuple[np.ndarray, np.ndarray, dict[str, Any]]:
    """Кривая спада энергии (обратное интегрирование Шрёдера), дБ относительно полной энергии.

    ``EDC(t) = ∫ₜ^∞ h²(τ) dτ``. При ``noise_comp`` (упрощённый метод Лундеби): оценивается
    шумовой пол по последним 10 % записи, ИХ усекается там, где сглаженная энергия приближается
    к полу ближе чем на ``margin_db``, из энергии вычитается мощность шума, а хвост за точкой
    усечения достраивается по экспоненте, найденной подгонкой.

    :return: (время, уровень EDC в дБ, служебные сведения).
    """
    e = np.asarray(h, dtype=np.float64) ** 2
    n = e.size
    info: dict[str, Any] = {"truncated": False, "trunc_index": n - 1, "floor_db": float("-inf")}
    if noise_comp and n > 400:
        n0 = float(e[int(n * 0.9):].mean())
        w = max(1, int(smooth_ms * 1e-3 * fs))
        es = np.convolve(e, np.ones(w) / w, mode="same")
        i_pk = int(np.argmax(es))
        peak = float(es[i_pk])
        es_db = 10 * np.log10(es / peak + 1e-30)
        floor_db = 10 * np.log10(n0 / peak + 1e-30)
        below = np.flatnonzero(es_db[i_pk:] <= floor_db + margin_db)
        tp = i_pk + (int(below[0]) if below.size else n - 1)
        info["floor_db"] = floor_db
        if tp - i_pk > 3 * w:
            idx = np.arange(i_pk, tp)
            slope, icpt = np.polyfit(idx, es_db[i_pk:tp], 1)
            if slope < -1e-9:
                q = 10 ** (slope / 10)  # во сколько раз падает энергия за отсчёт
                a_tp = peak * 10 ** ((icpt + slope * tp) / 10)
                tail = a_tp * q / (1 - q)
                e2 = np.maximum(e[: tp + 1] - n0, 0.0)
                edc = np.cumsum(e2[::-1])[::-1] + tail
                info.update(truncated=True, trunc_index=tp)
                return (np.arange(tp + 1) / fs,
                        10 * np.log10(edc / edc[0] + 1e-30), info)
    edc = np.cumsum(e[::-1])[::-1]
    return np.arange(n) / fs, 10 * np.log10(edc / edc[0] + 1e-30), info


def fit_decay(t: np.ndarray, edc_db: np.ndarray, hi: float, lo: float) -> tuple[float, tuple[float, float, float, float]]:
    """RT60 по наклону прямой, подогнанной к кривой спада между уровнями ``hi`` и ``lo`` (дБ).

    :return: (RT60 в секундах или nan, (наклон дБ/с, сдвиг дБ, t_начала, t_конца)).
    """
    nan_fit = (float("nan"),) * 4
    if edc_db.min() > lo:  # динамического диапазона не хватает
        return float("nan"), nan_fit
    idx = np.flatnonzero((edc_db <= hi) & (edc_db >= lo))
    if idx.size < 10:
        return float("nan"), nan_fit
    slope, icpt = np.polyfit(t[idx], edc_db[idx], 1)
    if slope >= 0:
        return float("nan"), nan_fit
    return -60.0 / float(slope), (float(slope), float(icpt), float(t[idx[0]]), float(t[idx[-1]]))


def estimate_rt60(h: np.ndarray, fs: int, noise_comp: bool = True) -> dict[str, Any]:
    """Оценки RT60 (EDT, T20, T30) по импульсной характеристике.

    Возвращает словарь: ``edt``, ``t20``, ``t30`` (секунды, nan — не определено),
    ``fits`` (параметры прямых), ``t``, ``edc`` (кривая Шрёдера) и ``info``.
    """
    t, edc, info = schroeder_edc(h, fs, noise_comp)
    out: dict[str, Any] = {"t": t, "edc": edc, "info": info, "fits": {}}
    for name, (hi, lo) in FIT_RANGES.items():
        rt, fit = fit_decay(t, edc, hi, lo)
        out[name] = rt
        out["fits"][name] = fit
    return out


def estimate_ir_deconv(wet: np.ndarray, dry: np.ndarray, fs: int, eps_rel: float = 1e-3,
                       ir_len_s: float = 3.0) -> np.ndarray:
    """Оценка ИХ по паре «сухой — реверберированный» сигнал (регуляризованное деление спектров).

    ``H = Y·conj(X) / (|X|² + ε·max|X|²)``; ε подавляет усиление шума там, где спектр
    сухого сигнала мал.
    """
    if eps_rel <= 0:
        raise ParameterError("параметр регуляризации eps должен быть > 0")
    n = max(wet.size, dry.size)
    nfft = int(2 ** math.ceil(math.log2(n)))
    x_f, y_f = np.fft.rfft(dry, nfft), np.fft.rfft(wet, nfft)
    power = np.abs(x_f) ** 2
    h_f = y_f * np.conj(x_f) / (power + eps_rel * power.max())
    return np.fft.irfft(h_f, nfft)[: int(ir_len_s * fs)]


def rt60_from_decay(wet: np.ndarray, fs: int, t_stop: float, noise_comp: bool = True) -> dict[str, Any]:
    """Оценка RT60 по спаду реверберированного сигнала после его остановки в момент ``t_stop``.

    Метод «прерываемого шума»: обратное интегрирование квадрата сигнала после остановки
    источника. Оценка по одной реализации шума менее устойчива, чем по ИХ.
    """
    seg = wet[int(t_stop * fs):]
    if seg.size < int(0.2 * fs):
        raise ParameterError("после остановки сигнала слишком мало отсчётов для оценки спада")
    return estimate_rt60(seg, fs, noise_comp)


def find_last_offset(x: np.ndarray, fs: int, drop_db: float = 25.0, frame_s: float = 0.02) -> float:
    """Момент последней остановки звука: конец последнего кадра с энергией выше (макс − drop_db)."""
    n = max(1, int(frame_s * fs))
    k = x.size // n
    frames = x[: k * n].reshape(k, n)
    e = 10 * np.log10(np.mean(frames**2, axis=1) + 1e-20)
    loud = np.flatnonzero(e > e.max() - drop_db)
    return float((loud[-1] + 1) * n / fs)


def octave_band_rt60(h: np.ndarray, fs: int, centers: Sequence[int] = OCTAVE_CENTERS,
                     noise_comp: bool = True) -> list[dict[str, float]]:
    """RT60 (T20 и T30) в октавных полосах: ИХ пропускается через полосовые фильтры."""
    out = []
    for fc in centers:
        hb = signal.sosfilt(octave_sos(fs, fc), h)
        est = estimate_rt60(hb, fs, noise_comp)
        out.append({"band_hz": float(fc), "t20": est["t20"], "t30": est["t30"], "edt": est["edt"]})
    return out


def filter_report(fs: int, centers: Sequence[int] = OCTAVE_CENTERS, order: int = 4) -> list[dict[str, float]]:
    """Параметры октавных фильтров: границы, порядок и затухание в полосе задерживания."""
    rows = []
    for fc in centers:
        sos = octave_sos(fs, fc, order)
        w, hh = signal.sosfreqz(sos, worN=[fc / 2, fc, fc * 2], fs=fs)
        db = 20 * np.log10(np.abs(hh) + 1e-12)
        rows.append({"center": float(fc), "f_lo": fc / math.sqrt(2), "f_hi": fc * math.sqrt(2),
                     "order": order, "gain_center_db": float(db[1]),
                     "att_half_db": float(-db[0]),
                     "att_double_db": float(-db[2]) if 2 * fc < 0.9 * fs / 2 else float("nan")})
    return rows
