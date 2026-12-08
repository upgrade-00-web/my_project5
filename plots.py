"""Графики лабораторной работы (matplotlib, бэкенд Agg — окна не открываются)."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy import signal  # noqa: E402

import metrics  # noqa: E402
import processing as proc  # noqa: E402
from stats import mean, select, std  # noqa: E402

DPI = 110
PALETTE = ["#1f77b4", "#d62728", "#2ca02c", "#ff7f0e", "#9467bd", "#8c564b"]
SPEC_DB_RANGE = 80.0  # динамический диапазон спектрограмм, дБ

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 10, "axes.grid": True, "grid.alpha": 0.3,
    "axes.spines.top": False, "axes.spines.right": False, "figure.facecolor": "white",
    "axes.titlesize": 11, "axes.labelsize": 10,
})


def _save(fig: plt.Figure, path: Path) -> Path:
    """Сохраняет рисунок в PNG и освобождает память."""
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=DPI, bbox_inches="tight")
    plt.close(fig)
    return path


def _spectrogram(ax: plt.Axes, x: np.ndarray, fs: int, vmax: float | None = None, nper: int = 512,
                 xlim: float | None = None) -> float:
    """Рисует спектрограмму (окно Ханна, перекрытие 75 %); возвращает верхнюю границу шкалы."""
    f, t, s = signal.spectrogram(x, fs, window="hann", nperseg=nper, noverlap=nper * 3 // 4)
    s_db = 10 * np.log10(s + 1e-14)
    top = float(s_db.max()) if vmax is None else vmax
    ax.pcolormesh(t, f, s_db, cmap="magma", vmin=top - SPEC_DB_RANGE, vmax=top, shading="auto")
    ax.set_xlabel("Время, с")
    ax.set_ylabel("Частота, Гц")
    ax.grid(False)
    if xlim:
        ax.set_xlim(0, xlim)
    return top


# ------------------------------------------------------------- часть А
def fig_overview(x: np.ndarray, fs: int, title: str, path: Path) -> Path:
    """Осциллограмма, фрагмент 50 мс, спектр (окно Ханна) и спектрограмма исходного сигнала."""
    fig, ax = plt.subplots(2, 2, figsize=(13, 7.5))
    t = np.arange(x.size) / fs
    ax[0, 0].plot(t, x, "k", lw=0.4)
    ax[0, 0].set(xlabel="Время, с", ylabel="Амплитуда", title="Осциллограмма")
    i0 = int(np.argmax(np.abs(x[: max(1, x.size // 2)]))) if x.size > 2000 else 0
    i0 = max(0, min(i0, x.size - int(0.05 * fs)))
    n = int(0.05 * fs)
    ax[0, 1].plot(t[i0:i0 + n] * 1e3, x[i0:i0 + n], "k.-", lw=0.7, ms=3)
    ax[0, 1].set(xlabel="Время, мс", ylabel="Амплитуда", title="Фрагмент 50 мс")
    nn = min(x.size, 1 << 15)
    w = signal.get_window("hann", nn)
    mag = 2 * np.abs(np.fft.rfft(x[:nn] * w)) / np.sum(w)
    ax[1, 0].plot(np.fft.rfftfreq(nn, 1 / fs), metrics.db(mag), "k", lw=0.6)
    ax[1, 0].set(xlabel="Частота, Гц", ylabel="Уровень, дБ", title="Амплитудный спектр, окно Ханна",
                 ylim=(-120, 0))
    _spectrogram(ax[1, 1], x, fs)
    ax[1, 1].set_title("Спектрограмма (окно 512 отсч. = 32 мс, шаг 8 мс)")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    return _save(fig, path)


# ------------------------------------------------------------- часть Б
def fig_ir_edc(h: np.ndarray, fs: int, rt60_set: float, est: dict[str, Any], path: Path) -> Path:
    """ИХ с огибающей, кривая Шрёдера с подогнанными прямыми и сравнение оценок с заданным RT60."""
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.4), gridspec_kw={"width_ratios": [1.2, 1.2, 0.8]})
    t = np.arange(h.size) / fs
    ax[0].plot(t, h, "k", lw=0.4, label="ИХ")
    env = np.exp(-3 * proc.LN10 * t / rt60_set)
    ax[0].plot(t, 3.5 * env, color=PALETTE[1], lw=1.2, ls="--", label="огибающая exp(−6,9·t/RT60)")
    ax[0].plot(t, -3.5 * env, color=PALETTE[1], lw=1.2, ls="--")
    ax[0].set(xlabel="Время, с", ylabel="h[n]", title="Импульсная характеристика (прямой звук h[0] не показан)",
              ylim=(-4, 4))
    ax[0].legend(loc="upper right")
    ax[1].plot(est["t"], est["edc"], "k", lw=1.5, label="кривая Шрёдера")
    for (name, col), ls in zip((("edt", PALETTE[2]), ("t20", PALETTE[0]), ("t30", PALETTE[3])), ("-", "--", ":")):
        slope, icpt, t0, t1 = est["fits"][name]
        if not math.isnan(slope):
            tt = np.linspace(0, est["t"][-1], 50)
            ax[1].plot(tt, icpt + slope * tt, color=col, ls=ls, lw=1.4,
                       label=f"{name.upper()}: {est[name]:.3f} с")
    ax[1].axhline(-60, color="gray", lw=0.8)
    ax[1].axvline(rt60_set, color=PALETTE[1], lw=1.2, label=f"заданное RT60 = {rt60_set:g} с")
    ax[1].set(xlabel="Время, с", ylabel="Уровень, дБ", ylim=(-80, 3), title="Обратное интегрирование Шрёдера")
    ax[1].legend(loc="upper right", fontsize=8)
    names = ["EDT", "T20", "T30"]
    vals = [est["edt"], est["t20"], est["t30"]]
    ax[2].bar(names, [0 if math.isnan(v) else v for v in vals], color=[PALETTE[2], PALETTE[0], PALETTE[3]])
    ax[2].axhline(rt60_set, color=PALETTE[1], ls="--", label="заданное")
    for i, v in enumerate(vals):
        ax[2].text(i, 0 if math.isnan(v) else v, "н/о" if math.isnan(v) else f"{v:.3f}", ha="center", va="bottom")
    ax[2].set(ylabel="RT60, с", title="Измеренное и заданное")
    ax[2].legend()
    fig.tight_layout()
    return _save(fig, path)


def fig_reverb_compare(dry: np.ndarray, wet: np.ndarray, fs: int, rt60: float, title: str, path: Path) -> Path:
    """Сухой и реверберированный сигналы: осциллограммы, спектры и спектрограммы в одинаковых масштабах."""
    fig = plt.figure(figsize=(14, 9))
    gs = fig.add_gridspec(3, 2)
    lim = 1.05 * max(np.max(np.abs(dry)), np.max(np.abs(wet)))
    xmax = wet.size / fs
    for i, (sig, name) in enumerate(((dry, "сухой"), (wet, f"после реверберации (RT60 = {rt60:g} с)"))):
        a = fig.add_subplot(gs[0, i])
        a.plot(np.arange(sig.size) / fs, sig, "k", lw=0.4)
        a.set(xlim=(0, xmax), ylim=(-lim, lim), xlabel="Время, с", ylabel="Амплитуда", title=name)
    a = fig.add_subplot(gs[1, :])
    for sig, name, col in ((dry, "сухой", "k"), (wet, "реверберированный", PALETTE[1])):
        nn = min(sig.size, 1 << 15)
        w = signal.get_window("hann", nn)
        mag = 2 * np.abs(np.fft.rfft(sig[:nn] * w)) / np.sum(w)
        a.plot(np.fft.rfftfreq(nn, 1 / fs), metrics.db(mag), col, lw=0.6, label=name, alpha=0.85)
    a.set(xlabel="Частота, Гц", ylabel="Уровень, дБ", ylim=(-110, 0), title="Амплитудные спектры (окно Ханна)")
    a.legend()
    a1, a2 = fig.add_subplot(gs[2, 0]), fig.add_subplot(gs[2, 1])
    top = _spectrogram(a1, dry, fs, xlim=xmax)
    a1.set_title("Спектрограмма: сухой")
    _spectrogram(a2, wet, fs, vmax=top, xlim=xmax)
    a2.set_title("Спектрограмма: после реверберации (та же шкала)")
    fig.suptitle(title, fontsize=13)
    fig.tight_layout()
    return _save(fig, path)


def fig_spectrogram_grid(dry: np.ndarray, wets: dict[float, np.ndarray], fs: int, title: str, path: Path) -> Path:
    """Спектрограммы сухого сигнала и результатов при разных RT60 (одна цветовая шкала)."""
    n = 1 + len(wets)
    fig, axes = plt.subplots(1, n, figsize=(4.6 * n, 4.2), sharey=True)
    xmax = max(w.size for w in wets.values()) / fs
    top = _spectrogram(axes[0], dry, fs, xlim=xmax)
    axes[0].set_title("сухой")
    for ax, (rt, w) in zip(axes[1:], wets.items()):
        _spectrogram(ax, w, fs, vmax=top, xlim=xmax)
        ax.set_title(f"RT60 = {rt:g} с")
        ax.set_ylabel("")
    fig.suptitle(title, y=1.02)
    fig.tight_layout()
    return _save(fig, path)


def fig_edc_family(rt_values: Sequence[float], fs: int, path: Path, seed: int = 19) -> Path:
    """Кривые Шрёдера для нескольких заданных RT60: время −60 дБ совпадает с заданным RT60."""
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for rt, col in zip(rt_values, PALETTE * 2):
        est = proc.estimate_rt60(proc.synth_ir(fs, rt, seed), fs)
        ax[0].plot(est["t"], est["edc"], color=col, lw=1.4, label=f"RT60 = {rt:g} с (T30 = {est['t30']:.3f})")
        ax[0].axvline(rt, color=col, lw=0.8, ls=":")
        ax[1].plot(est["t"] / rt, est["edc"], color=col, lw=1.4)
    for a in ax:
        a.axhline(-60, color="gray", lw=0.8)
        a.set_ylim(-80, 3)
        a.set_ylabel("Уровень, дБ")
    ax[0].set(xlabel="Время, с", title="Кривые Шрёдера (вертикали — заданные RT60)")
    ax[0].legend(fontsize=8)
    ax[1].set(xlabel="Время / RT60", xlim=(0, 1.5), title="Те же кривые в нормированном времени")
    fig.tight_layout()
    return _save(fig, path)


def fig_filterbank(fs: int, centers: Sequence[int], path: Path, order: int = 4) -> Path:
    """АЧХ октавных полосовых фильтров Баттерворта."""
    fig, ax = plt.subplots(figsize=(9.5, 4.4))
    for fc, col in zip(centers, PALETTE * 2):
        w, h = signal.sosfreqz(proc.octave_sos(fs, fc, order), worN=8192, fs=fs)
        ax.semilogx(w[1:], 20 * np.log10(np.abs(h[1:]) + 1e-12), color=col, label=f"{fc} Гц")
    ax.axhline(-3, color="gray", ls=":", lw=0.8)
    ax.set(xlabel="Частота, Гц", ylabel="АЧХ, дБ", ylim=(-80, 5), xlim=(40, fs / 2),
           title=f"Октавные полосовые фильтры Баттерворта (прототип {order}-го порядка, 2·{order} полюсов)")
    ax.legend(ncol=3, fontsize=8, loc="lower center")
    return _save(fig, path)


# ------------------------------------------------------------- часть В
def _group(rows: list[dict], key: str) -> list[Any]:
    """Уникальные значения поля в порядке появления."""
    seen: list[Any] = []
    for r in rows:
        if r[key] not in seen:
            seen.append(r[key])
    return seen


def _vals(rows: list[dict], key: str = "rt60_meas") -> list[float]:
    """Числовые значения поля без nan."""
    return [float(r[key]) for r in rows if not math.isnan(float(r[key]))]


def fig_set_vs_measured(rows: list[dict], path: Path) -> Path:
    """Измеренное и заданное RT60 (среднее ± СКО по реализациям ИХ) и относительная ошибка."""
    sel = select(rows, experiment="ir_clean")
    sets = _group(sel, "rt60_set")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8))
    lim = max(sets) * 1.08
    ax[0].plot([0, lim], [0, lim], "k--", lw=1, label="идеал y = x")
    est_names = ["t20", "t30", "edt"]
    width = 0.025 * lim
    for k, (est, col) in enumerate(zip(est_names, (PALETTE[0], PALETTE[3], PALETTE[2]))):
        m = [mean(_vals(select(sel, rt60_set=s, estimator=est))) for s in sets]
        sd = [std(_vals(select(sel, rt60_set=s, estimator=est))) for s in sets]
        ax[0].errorbar(np.array(sets) + (k - 1) * width, m, yerr=sd, fmt="o", color=col, capsize=3, ms=5,
                       label=est.upper())
        e = [mean([float(r["err_pct"]) for r in select(sel, rt60_set=s, estimator=est)
                   if not math.isnan(float(r["err_pct"]))]) for s in sets]
        es = [std([float(r["err_pct"]) for r in select(sel, rt60_set=s, estimator=est)
                   if not math.isnan(float(r["err_pct"]))]) for s in sets]
        x = np.arange(len(sets)) + (k - 1) * 0.26
        ax[1].bar(x, e, 0.25, yerr=es, color=col, capsize=2, label=est.upper())
    ax[0].set(xlabel="Заданное RT60, с", ylabel="Измеренное RT60, с", xlim=(0, lim), ylim=(0, lim),
              title="Измеренное и заданное RT60 (10 реализаций ИХ)")
    ax[0].legend()
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xticks(range(len(sets)))
    ax[1].set_xticklabels([f"{s:g}" for s in sets])
    ax[1].set(xlabel="Заданное RT60, с", ylabel="Ошибка, %", title="Относительная ошибка оценки")
    ax[1].legend()
    fig.tight_layout()
    return _save(fig, path)


def fig_noise_comp(rows: list[dict], path: Path) -> Path:
    """Ошибка оценки при шуме в ИХ: без компенсации и с компенсацией (усечение + вычитание шума)."""
    sel = select(rows, experiment="ir_noise")
    pnrs = _group(sel, "pnr_db")
    labels = [("inf" if math.isinf(float(p)) else f"{p:g}") for p in pnrs]
    fig, ax = plt.subplots(1, 3, figsize=(17, 4.6))
    for a, est in zip(ax[:2], ("t20", "t30")):
        for comp, col, name in ((False, PALETTE[1], "без компенсации шума"), (True, PALETTE[2], "с компенсацией")):
            part = [select(sel, pnr_db=p, estimator=est, noise_comp=comp) for p in pnrs]
            m = [mean([float(r["err_pct"]) for r in g if not math.isnan(float(r["err_pct"]))]) for g in part]
            a.plot(range(len(pnrs)), m, "o-", color=col, label=name)
        a.axhline(0, color="k", lw=0.8)
        a.set_xticks(range(len(pnrs)))
        a.set_xticklabels(labels)
        a.set(xlabel="Отношение хвоста ИХ к шуму, дБ", ylabel="Ошибка RT60, %",
              title=f"{est.upper()}: ошибка оценки (RT60 = 1,2 с)")
        a.set_yscale("symlog", linthresh=10)
        a.legend()
    share = [100 * mean([1.0 if math.isnan(float(r["rt60_meas"])) else 0.0
                         for r in select(sel, pnr_db=p, estimator="t30", noise_comp=True)]) for p in pnrs]
    share20 = [100 * mean([1.0 if math.isnan(float(r["rt60_meas"])) else 0.0
                           for r in select(sel, pnr_db=p, estimator="t20", noise_comp=True)]) for p in pnrs]
    ax[2].plot(range(len(pnrs)), share20, "o-", color=PALETTE[0], label="T20")
    ax[2].plot(range(len(pnrs)), share, "s--", color=PALETTE[3], label="T30")
    ax[2].set_xticks(range(len(pnrs)))
    ax[2].set_xticklabels(labels)
    ax[2].set(xlabel="Отношение хвоста ИХ к шуму, дБ", ylabel="Не определено, %",
              title="Доля прогонов без оценки (динамического диапазона не хватило)")
    ax[2].legend()
    fig.tight_layout()
    return _save(fig, path)


def fig_deconv(rows: list[dict], path: Path) -> Path:
    """Тепловые карты ошибки T20 при оценке ИХ деконволюцией: регуляризация ε × SNR записи."""
    sel = select(rows, experiment="deconv", estimator="t20")
    signals = _group(sel, "file")
    epss = sorted({float(r["eps_rel"]) for r in sel})
    snrs = _group(sel, "snr_db")
    fig, axes = plt.subplots(1, len(signals), figsize=(5.2 * len(signals), 4.4), sharey=True)
    data_all = []
    for name in signals:
        d = np.array([[mean([abs(float(r["err_pct"])) for r in select(sel, file=name, snr_db=s, eps_rel=e)
                             if not math.isnan(float(r["err_pct"]))] or [float("nan")]) for e in epss]
                      for s in snrs])
        data_all.append(d)
    vmax = float(np.nanmax(np.concatenate([d.ravel() for d in data_all])))
    vmax = min(vmax, 100.0)
    for ax, name, d in zip(np.atleast_1d(axes), signals, data_all):
        im = ax.imshow(d, cmap="viridis_r", aspect="auto", vmin=0, vmax=vmax)
        ax.set_xticks(range(len(epss)))
        ax.set_xticklabels([f"{e:g}" for e in epss])
        ax.set_yticks(range(len(snrs)))
        ax.set_yticklabels(["∞" if math.isinf(float(s)) else f"{s:g}" for s in snrs])
        for i in range(d.shape[0]):
            for j in range(d.shape[1]):
                ax.text(j, i, "н/о" if math.isnan(d[i, j]) else f"{d[i, j]:.0f}", ha="center", va="center",
                        fontsize=9, color="white" if (not math.isnan(d[i, j]) and d[i, j] > vmax / 2) else "black")
        ax.set_title(name.replace("dry_", "") + f": |ошибка T20|, %")
        ax.set_xlabel("регуляризация ε")
        ax.grid(False)
    np.atleast_1d(axes)[0].set_ylabel("SNR записи, дБ")
    fig.colorbar(im, ax=axes, fraction=0.025, pad=0.02)
    return _save(fig, path)


def fig_decay_method(rows: list[dict], path: Path) -> Path:
    """Разброс оценок по спаду шумового импульса (прерываемый шум) при разных RT60."""
    sel = select(rows, experiment="decay")
    sets = _group(sel, "rt60_set")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    for a, est in zip(ax, ("t20", "edt")):
        data = [[float(r["err_pct"]) for r in select(sel, rt60_set=s, estimator=est)
                 if not math.isnan(float(r["err_pct"]))] for s in sets]
        a.boxplot(data, tick_labels=[f"{s:g}" for s in sets], patch_artist=True,
                  boxprops={"facecolor": "#aec7e8"}, medianprops={"color": "k"})
        a.axhline(0, color="k", lw=0.8)
        a.set(xlabel="Заданное RT60, с", ylabel="Ошибка, %",
              title=f"{est.upper()} по спаду записи (10 реализаций)")
    fig.tight_layout()
    return _save(fig, path)


def fig_bands(rows: list[dict], path: Path) -> Path:
    """RT60 в октавных полосах: заданное и измеренное (среднее ± СКО)."""
    sel = select(rows, experiment="bands")
    bands = _group(sel, "band_hz")
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.6))
    sets = [float(select(sel, band_hz=b)[0]["rt60_set"]) for b in bands]
    ax[0].plot(range(len(bands)), sets, "k--o", label="заданное")
    for est, col, off in (("t20", PALETTE[0], -0.08), ("t30", PALETTE[3], 0.08)):
        m = [mean(_vals(select(sel, band_hz=b, estimator=est))) for b in bands]
        sd = [std(_vals(select(sel, band_hz=b, estimator=est))) for b in bands]
        ax[0].errorbar(np.arange(len(bands)) + off, m, yerr=sd, fmt="s", color=col, capsize=3, label=est.upper())
    ax[0].set_xticks(range(len(bands)))
    ax[0].set_xticklabels([f"{b:g}" for b in bands])
    ax[0].set(xlabel="Центральная частота полосы, Гц", ylabel="RT60, с", title="RT60 по октавным полосам")
    ax[0].legend()
    for est, col, off in (("t20", PALETTE[0], -0.18), ("t30", PALETTE[3], 0.18)):
        e = [mean([float(r["err_pct"]) for r in select(sel, band_hz=b, estimator=est)
                   if not math.isnan(float(r["err_pct"]))]) for b in bands]
        ax[1].bar(np.arange(len(bands)) + off, e, 0.35, color=col, label=est.upper())
    ax[1].axhline(0, color="k", lw=0.8)
    ax[1].set_xticks(range(len(bands)))
    ax[1].set_xticklabels([f"{b:g}" for b in bands])
    ax[1].set(xlabel="Центральная частота полосы, Гц", ylabel="Ошибка, %", title="Относительная ошибка")
    ax[1].legend()
    fig.tight_layout()
    return _save(fig, path)


def fig_timing(rows: list[dict], path: Path) -> Path:
    """Время свёртки сигнала 2 с с ИХ разной длины тремя способами."""
    sel = select(rows, experiment="timing")
    methods = _group(sel, "method")
    fig, ax = plt.subplots(figsize=(8.5, 4.6))
    for m, col, mk in zip(methods, PALETTE, "osd"):
        pts = sorted((float(r["ir_s"]), float(r["time_ms"])) for r in select(sel, method=m))
        ax.loglog([p[0] for p in pts], [p[1] for p in pts], mk + "-", color=col, label=m)
    ax.set(xlabel="Длина ИХ, с", ylabel="Время свёртки, мс",
           title="Время свёртки: сигнал 2 с, fs = 16 кГц")
    ax.legend()
    return _save(fig, path)


def fig_signals_overview(signals: dict[str, np.ndarray], fs: int, path: Path) -> Path:
    """Три тестовых сигнала: осциллограммы и спектрограммы."""
    n = len(signals)
    fig, axes = plt.subplots(2, n, figsize=(5.2 * n, 6))
    for j, (name, x) in enumerate(signals.items()):
        axes[0, j].plot(np.arange(x.size) / fs, x, "k", lw=0.4)
        axes[0, j].set(title=name, xlabel="Время, с", ylabel="Амплитуда", ylim=(-0.8, 0.8))
        _spectrogram(axes[1, j], x, fs)
    fig.tight_layout()
    return _save(fig, path)
