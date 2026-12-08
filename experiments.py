"""Часть В: исследование параметров. Прогоны → CSV → таблицы → графики → REPORT.md."""
from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Callable

import numpy as np
from scipy import signal

import metrics
import plots
import processing as proc
import synth
from audioio import read_wav, write_wav
from report import Figure, Section, Table, write_table
from stats import mean, select, std

FS = synth.FS
RT60_SET = (0.3, 0.6, 0.9, 1.2, 1.8, 2.5)
SEEDS = tuple(range(100, 110))          # 10 реализаций случайной ИХ
PNR_VALUES = (math.inf, 60.0, 50.0, 40.0, 30.0, 20.0)
DECONV_RT60 = (0.4, 0.9, 1.6)
DECONV_SNR = (math.inf, 40.0, 30.0, 20.0)
DECONV_EPS = (1e-7, 1e-6, 1e-5, 1e-4, 1e-3)
DECAY_RT60 = (0.3, 0.6, 0.9, 1.2, 1.8)
BAND_RT60 = (1.6, 1.5, 1.3, 1.1, 0.8, 0.5)   # заданное RT60 в полосах 125…4000 Гц
TIMING_IR = (0.1, 0.25, 0.5, 1.0, 2.0)
DEMO_RT60 = 1.2

CSV_COLUMNS = ["experiment", "file", "method", "params", "seed", "rt60_set", "estimator", "rt60_meas",
               "err_s", "err_pct", "time_ms", "pnr_db", "noise_comp", "snr_db", "eps_rel", "band_hz", "ir_s"]


def _row(experiment: str, file: str, method: str, params: str, seed: int | str, rt60_set: float | str,
         estimator: str, meas: float, time_ms: float, **extra: Any) -> dict[str, Any]:
    """Строка таблицы экспериментов; ошибки считаются относительно заданного RT60."""
    if isinstance(rt60_set, float):
        err_s, err_pct = metrics.rt60_error(meas, rt60_set)
    else:
        err_s = err_pct = float("nan")
    row = {c: "" for c in CSV_COLUMNS}
    row.update(experiment=experiment, file=file, method=method, params=params, seed=seed,
               rt60_set=rt60_set, estimator=estimator, rt60_meas=meas, err_s=err_s, err_pct=err_pct,
               time_ms=round(time_ms, 3))
    row.update(extra)
    return row


def load_dry_signals(sounds_dir: Path) -> dict[str, np.ndarray]:
    """Читает сухие сигналы из каталога; отсутствующие создаёт синтезатором (с записью в WAV)."""
    out = {}
    for name in synth.GENERATORS:
        p = sounds_dir / f"{name}.wav"
        if not p.is_file():
            write_wav(p, FS, synth.make_dry(name, FS))
        fs, x, _ = read_wav(p)
        if fs != FS:
            raise ValueError(f"{p.name}: ожидалась частота {FS} Гц")
        out[name] = x
    return out


# --------------------------------------------------------------------- прогоны
def collect(dry: dict[str, np.ndarray], log: Callable[[str], None] = print) -> list[dict[str, Any]]:
    """Выполняет все серии экспериментов, возвращает строки результатов."""
    rows: list[dict[str, Any]] = []

    # 1. оценка по точной ИХ: заданное RT60 × реализация ИХ × оценка
    for rt in RT60_SET:
        for seed in SEEDS:
            h = proc.synth_ir(FS, rt, seed)
            est, sec = metrics.timed(proc.estimate_rt60, h, FS)
            for name in ("t20", "t30", "edt"):
                rows.append(_row("ir_clean", "synthetic_ir", "schroeder", f"len=1.5xRT60 seed={seed}", seed,
                                 rt, name, est[name], sec * 1000))
    log(f"  ir_clean: {len(RT60_SET)} значений RT60 × {len(SEEDS)} реализаций")

    # 2. шум в измеренной ИХ, с компенсацией и без
    rt = 1.2
    for pnr in PNR_VALUES:
        for comp in (False, True):
            for seed in SEEDS[:5]:
                h = proc.synth_ir(FS, rt, seed)
                if math.isfinite(pnr):
                    h = h + np.random.default_rng(1000 + seed).normal(0, 10 ** (-pnr / 20), h.size)
                est, sec = metrics.timed(proc.estimate_rt60, h, FS, comp)
                for name in ("t20", "t30", "edt"):
                    rows.append(_row("ir_noise", "synthetic_ir", "schroeder", f"noise_comp={comp}", seed, rt,
                                     name, est[name], sec * 1000, pnr_db=pnr, noise_comp=comp))
    log(f"  ir_noise: {len(PNR_VALUES)} уровней шума × компенсация вкл/выкл × 5 реализаций")

    # 3. измерение по записи: деконволюция сухого и реверберированного сигналов
    for name, x in dry.items():
        for rt in DECONV_RT60:
            h = proc.synth_ir(FS, rt, 19)
            wet0 = signal.fftconvolve(x, h)
            for snr in DECONV_SNR:
                wet = wet0 if math.isinf(snr) else proc.add_noise_snr(wet0, snr, seed=7)
                for eps in DECONV_EPS:
                    h_est, sec = metrics.timed(proc.estimate_ir_deconv, wet, x, FS, eps)
                    est = proc.estimate_rt60(h_est, FS)
                    for e in ("t20", "t30"):
                        rows.append(_row("deconv", name, "deconvolution", f"eps={eps:g}", 19, rt, e, est[e],
                                         sec * 1000, snr_db=snr, eps_rel=eps))
    log(f"  deconv: {len(dry)} сигнала × {len(DECONV_RT60)} RT60 × {len(DECONV_SNR)} SNR × {len(DECONV_EPS)} ε")

    # 4. оценка по спаду шумового импульса (прерываемый шум)
    for rt in DECAY_RT60:
        for seed in SEEDS:
            x = synth.noise_burst(FS, seed=seed)
            wet = signal.fftconvolve(x, proc.synth_ir(FS, rt, seed + 1000))  # другой seed: иначе шум и ИХ коррелируют
            est, sec = metrics.timed(proc.rt60_from_decay, wet, FS, 1.0)
            for e in ("t20", "t30", "edt"):
                rows.append(_row("decay", "dry_noise", "decay_after_stop", f"seed={seed}", seed, rt, e,
                                 est[e], sec * 1000))
    log(f"  decay: {len(DECAY_RT60)} значений RT60 × {len(SEEDS)} реализаций")

    # 5. октавные полосы
    for seed in SEEDS:
        h = proc.synth_ir_banded(FS, BAND_RT60, seed)
        res, sec = metrics.timed(proc.octave_band_rt60, h, FS)
        for band, r in zip(res, BAND_RT60):
            for e in ("t20", "t30"):
                rows.append(_row("bands", "synthetic_ir", "schroeder_band", f"seed={seed}", seed, r, e,
                                 band[e], sec * 1000, band_hz=band["band_hz"]))
    log(f"  bands: {len(BAND_RT60)} полос × {len(SEEDS)} реализаций")

    # 6. время свёртки
    sig = np.random.default_rng(3).standard_normal(2 * FS)
    for ir_s in TIMING_IR:
        h = np.random.default_rng(4).standard_normal(int(ir_s * FS))
        for name, fn in (("fftconvolve", signal.fftconvolve), ("oaconvolve", signal.oaconvolve),
                         ("np.convolve", np.convolve)):
            _, sec = metrics.timed(fn, sig, h, repeats=2)
            rows.append(_row("timing", "noise_2s", name, f"ir={ir_s}s", "", "", "", float("nan"), sec * 1000,
                             ir_s=ir_s))
    log("  timing: 3 способа свёртки × 5 длин ИХ")
    return rows


# --------------------------------------------------------------------- таблицы
def _sel_est(rows: list[dict], est: str, **cond: Any) -> list[float]:
    """Значения RT60 выбранной оценки без nan."""
    return [float(r["rt60_meas"]) for r in select(rows, estimator=est, **cond)
            if not math.isnan(float(r["rt60_meas"]))]


def _err(rows: list[dict], est: str, **cond: Any) -> float:
    """Средняя относительная ошибка, %, по выбранным строкам (nan, если оценок нет)."""
    v = [float(r["err_pct"]) for r in select(rows, estimator=est, **cond) if not math.isnan(float(r["err_pct"]))]
    return mean(v) if v else float("nan")


def _undefined(rows: list[dict], est: str, **cond: Any) -> float:
    """Доля прогонов, где оценку получить не удалось, %."""
    sel = select(rows, estimator=est, **cond)
    return 100.0 * mean([1.0 if math.isnan(float(r["rt60_meas"])) else 0.0 for r in sel]) if sel else float("nan")


def build_tables(rows: list[dict], dry: dict[str, np.ndarray], infos: dict[str, Any]) -> dict[str, Table]:
    """Строит все таблицы отчёта."""
    T: dict[str, Table] = {}

    # Часть А: параметры исходных сигналов
    body = []
    for name, x in dry.items():
        info = infos[name]
        pk = ", ".join(f"{f:.0f}" for f, _ in metrics.spectral_peaks(x, FS, 4))
        body.append([name + ".wav", info.fs, info.bits, info.channels, info.duration, metrics.peak_db(x),
                     metrics.rms_db(x), metrics.crest_factor(x), metrics.clipped_samples(x),
                     metrics.bandwidth_hz(x, FS), pk])
    T["signals"] = Table(
        "signals", "Параметры исходных («сухих») сигналов",
        ["Файл", "fд, Гц", "Бит", "Каналов", "Длит., с", "Пик, дБFS", "RMS, дБFS", "Пик-фактор",
         "Перегрузка, отсч.", "95 % энергии до, Гц", "Главные пики спектра, Гц"],
        body, digits=2, col_digits={"fд, Гц": 0, "Пик-фактор": 2},
        note="Сигналы синтезированы (synth.py); эталон реверберации известен точно.")

    # фильтры
    fr = proc.filter_report(FS)
    T["filters"] = Table(
        "filters", "Октавные полосовые фильтры (тип: БИХ Баттерворта, секции 2-го порядка)",
        ["Центр, Гц", "Нижняя граница, Гц", "Верхняя граница, Гц", "Порядок", "Усиление в центре, дБ",
         "Затухание на f/2, дБ", "Затухание на 2f, дБ"],
        [[r["center"], r["f_lo"], r["f_hi"], f"{2 * r['order']} (прототип {r['order']})", r["gain_center_db"],
          r["att_half_db"], r["att_double_db"]] for r in fr],
        digits=1, col_digits={"Центр, Гц": 0, "Нижняя граница, Гц": 0, "Верхняя граница, Гц": 0},
        note="Границы по уровню −3 дБ; fд = 16 кГц, диапазон до частоты Найквиста 8 кГц.")

    # Часть В: точная ИХ
    sel = select(rows, experiment="ir_clean")
    sets = sorted({float(r["rt60_set"]) for r in sel})
    body = []
    for s in sets:
        line: list[Any] = [s]
        for e in ("t20", "t30", "edt"):
            v = _sel_est(sel, e, rt60_set=s)
            line += [mean(v), std(v), _err(sel, e, rt60_set=s)]
        body.append(line)
    T["rt60_clean"] = Table(
        "rt60_clean", "Заданное и измеренное RT60 по точной ИХ (среднее по 10 реализациям, σ — разброс)",
        ["Заданное RT60, с", "T20, с", "σ T20, с", "Ошибка T20, %", "T30, с", "σ T30, с", "Ошибка T30, %",
         "EDT, с", "σ EDT, с", "Ошибка EDT, %"], body, digits=3,
        col_digits={"Ошибка T20, %": 2, "Ошибка T30, %": 2, "Ошибка EDT, %": 2},
        note="T20 и T30 — экстраполяция наклона на 60 дБ по участкам −5…−25 и −5…−35 дБ, EDT — по 0…−10 дБ.")

    # шум в ИХ
    sel = select(rows, experiment="ir_noise")
    body = []
    for p in PNR_VALUES:
        body.append(["∞" if math.isinf(p) else f"{p:g}",
                     _err(sel, "t20", pnr_db=p, noise_comp=False), _err(sel, "t20", pnr_db=p, noise_comp=True),
                     _err(sel, "t30", pnr_db=p, noise_comp=False), _err(sel, "t30", pnr_db=p, noise_comp=True),
                     _undefined(sel, "t20", pnr_db=p, noise_comp=True),
                     _undefined(sel, "t30", pnr_db=p, noise_comp=True)])
    T["noise"] = Table(
        "noise", "Ошибка RT60, %, при шуме в измеренной ИХ (заданное RT60 = 1,2 с, 5 реализаций)",
        ["Хвост/шум, дБ", "T20 без комп.", "T20 с комп.", "T30 без комп.", "T30 с комп.",
         "T20 не опр., %", "T30 не опр., %"], body, digits=1,
        note="Компенсация: усечение ИХ у шумового пола, вычитание мощности шума, достройка хвоста по экспоненте. "
             "«Не опр.» — динамического диапазона не хватило для заданного участка подгонки.")

    # деконволюция
    sel = select(rows, experiment="deconv", estimator="t20")
    body = []
    for name in dry:
        for rt in DECONV_RT60:
            for snr in DECONV_SNR:
                body.append([name.replace("dry_", ""), rt, "∞" if math.isinf(snr) else f"{snr:g}"]
                            + [_err(sel, "t20", file=name, rt60_set=rt, snr_db=snr, eps_rel=e) for e in DECONV_EPS])
    T["deconv"] = Table(
        "deconv", "Ошибка T20, %, при оценке ИХ по записи (деконволюция): сигнал × RT60 × SNR × ε",
        ["Сигнал", "RT60, с", "SNR записи, дБ"] + [f"ε = {e:g}" for e in DECONV_EPS], body, digits=1)
    body = []
    for name in dry:
        line = [name.replace("dry_", "")]
        for e in DECONV_EPS:
            v = [abs(float(r["err_pct"])) for r in select(sel, file=name, eps_rel=e)
                 if not math.isnan(float(r["err_pct"]))]
            line.append(mean(v) if v else float("nan"))
        body.append(line)
    T["deconv_summary"] = Table(
        "deconv_summary", "Средняя |ошибка T20|, % по всем RT60 и SNR в зависимости от регуляризации ε",
        ["Сигнал"] + [f"ε = {e:g}" for e in DECONV_EPS], body, digits=1)

    # спад после остановки
    sel = select(rows, experiment="decay")
    body = []
    for rt in DECAY_RT60:
        t20, edt = _sel_est(sel, "t20", rt60_set=rt), _sel_est(sel, "edt", rt60_set=rt)
        e20 = [abs(float(r["err_pct"])) for r in select(sel, estimator="t20", rt60_set=rt)
               if not math.isnan(float(r["err_pct"]))]
        body.append([rt, mean(t20), std(t20), _err(sel, "t20", rt60_set=rt), mean(e20), mean(edt), std(edt),
                     _err(sel, "edt", rt60_set=rt)])
    T["decay"] = Table(
        "decay", "RT60 по спаду записи после остановки шумового импульса (10 реализаций)",
        ["Заданное RT60, с", "T20, с", "σ T20, с", "Ошибка T20, %", "Ср. |ош. T20|, %", "EDT, с", "σ EDT, с",
         "Ошибка EDT, %"], body, digits=3,
        col_digits={"Ошибка T20, %": 1, "Ср. |ош. T20|, %": 1, "Ошибка EDT, %": 1})

    # октавные полосы
    sel = select(rows, experiment="bands")
    body = []
    for b, rt in zip(proc.OCTAVE_CENTERS, BAND_RT60):
        t20, t30 = _sel_est(sel, "t20", band_hz=float(b)), _sel_est(sel, "t30", band_hz=float(b))
        body.append([b, rt, mean(t20), std(t20), _err(sel, "t20", band_hz=float(b)), mean(t30), std(t30),
                     _err(sel, "t30", band_hz=float(b))])
    T["bands"] = Table(
        "bands", "RT60 по октавным полосам: заданное и измеренное (10 реализаций)",
        ["Полоса, Гц", "Заданное, с", "T20, с", "σ T20, с", "Ошибка T20, %", "T30, с", "σ T30, с",
         "Ошибка T30, %"], body, digits=3,
        col_digits={"Полоса, Гц": 0, "Ошибка T20, %": 1, "Ошибка T30, %": 1},
        note="Ошибка растёт с частотой: октавные фильтры перекрываются на уровне −3 дБ, и в полосу с быстрым спадом "
             "попадает энергия соседней, более «гулкой» полосы. Систематическая ошибка зависит от перепада RT60 "
             "между соседними полосами.")

    # время свёртки
    sel = select(rows, experiment="timing")
    body = []
    for ir in TIMING_IR:
        ms = {m: float(select(sel, method=m, ir_s=ir)[0]["time_ms"]) for m in ("fftconvolve", "oaconvolve", "np.convolve")}
        body.append([ir, ms["fftconvolve"], ms["oaconvolve"], ms["np.convolve"], ms["np.convolve"] / ms["fftconvolve"]])
    T["timing"] = Table(
        "timing", "Время свёртки сигнала 2 с (fд = 16 кГц), мс",
        ["Длина ИХ, с", "fftconvolve", "oaconvolve", "np.convolve", "np.convolve / fftconvolve"],
        body, digits=1, col_digits={"Длина ИХ, с": 2, "np.convolve / fftconvolve": 0},
        note="Время зависит от компьютера.")
    return T


def best_eps(rows: list[dict], name: str) -> float:
    """Регуляризация с наименьшей средней |ошибкой T20| для сигнала (по серии deconv)."""
    sel = select(rows, experiment="deconv", estimator="t20", file=name)
    score = {}
    for e in DECONV_EPS:
        v = [abs(float(r["err_pct"])) for r in select(sel, eps_rel=e) if not math.isnan(float(r["err_pct"]))]
        score[e] = mean(v) if v else float("inf")
    return min(score, key=score.get)


def demo_table(dry: dict[str, np.ndarray], eps_by_signal: dict[str, float],
               rt60: float = DEMO_RT60) -> tuple[Table, dict[str, np.ndarray], np.ndarray]:
    """Реверберация каждого сухого сигнала и сравнение заданного и измеренного RT60 (часть Б)."""
    h = proc.synth_ir(FS, rt60, 19)
    est = proc.estimate_rt60(h, FS)
    wets, body = {}, []
    for name, x in dry.items():
        y = proc.reverberate(x, h)
        wets[name] = y
        h_est = proc.estimate_ir_deconv(signal.fftconvolve(x, h), x, FS, eps_by_signal[name])
        e2 = proc.estimate_rt60(h_est, FS)
        body.append([name.replace("dry_", ""), rt60, est["t20"], est["t30"], est["edt"], eps_by_signal[name], e2["t20"],
                     metrics.rt60_error(e2["t20"], rt60)[1], x.size / FS, y.size / FS,
                     metrics.rms_db(x), metrics.rms_db(y), metrics.crest_factor(x), metrics.crest_factor(y)])
    tab = Table(
        "reverb_demo", f"Реверберация с заданным RT60 = {rt60:g} с: измеренное RT60 и изменение сигнала",
        ["Сигнал", "Заданное, с", "T20 по ИХ, с", "T30 по ИХ, с", "EDT по ИХ, с", "ε", "T20 по записи, с",
         "Ошибка по записи, %", "Длит. до, с", "Длит. после, с", "RMS до, дБFS", "RMS после, дБFS",
         "Пик-ф. до", "Пик-ф. после"], body, digits=3,
        col_digits={"ε": 7, "Ошибка по записи, %": 2, "Длит. до, с": 2, "Длит. после, с": 2, "RMS до, дБFS": 1,
                    "RMS после, дБFS": 1, "Пик-ф. до": 2, "Пик-ф. после": 2},
        note="Результат нормализован по пику к пику входа; «по записи» — деконволюция пары сухой/мокрый сигнал; ε выбрано для каждого сигнала по минимуму ошибки в таблице 6."
             "")
    return tab, wets, h


# --------------------------------------------------------------------- запуск
def run_benchmark(sounds_dir: Path, out_dir: Path, log: Callable[[str], None] = print
                  ) -> tuple[list[dict[str, Any]], list[Section]]:
    """Полный эксперимент; возвращает строки CSV и разделы отчёта."""
    dry = load_dry_signals(sounds_dir)
    infos = {n: read_wav(sounds_dir / f"{n}.wav")[2] for n in dry}
    rows = collect(dry, log)
    tabs = build_tables(rows, dry, infos)
    demo_tab, wets, h_demo = demo_table(dry, {n: best_eps(rows, n) for n in dry})
    tabs["reverb_demo"] = demo_tab
    for t in tabs.values():
        write_table(t, out_dir / "tables")

    figs_dir, snd_dir = out_dir / "figures", out_dir / "sounds"
    F: dict[str, Figure] = {}
    F["signals"] = Figure(plots.fig_signals_overview(dry, FS, figs_dir / "dry_signals.png"),
                          "Исходные сухие сигналы: осциллограммы и спектрограммы")
    F["overview"] = Figure(plots.fig_overview(dry["dry_speech"], FS, "Часть А: анализ сигнала dry_speech.wav",
                                              figs_dir / "overview_dry_speech.png"),
                           "Анализ исходной модели речи: осциллограмма, фрагмент, спектр, спектрограмма")
    F["bank"] = Figure(plots.fig_filterbank(FS, proc.OCTAVE_CENTERS, figs_dir / "octave_filters.png"),
                       "АЧХ октавных полосовых фильтров")
    est = proc.estimate_rt60(h_demo, FS)
    F["irdecay"] = Figure(plots.fig_ir_edc(h_demo, FS, DEMO_RT60, est, figs_dir / "ir_schroeder.png"),
                          f"ИХ, кривая Шрёдера и оценки RT60 (заданное {DEMO_RT60:g} с)")
    F["family"] = Figure(plots.fig_edc_family((0.3, 0.6, 1.2, 1.8, 2.5), FS, figs_dir / "schroeder_family.png"),
                         "Кривые Шрёдера при разных заданных RT60")
    F["compare"] = Figure(
        plots.fig_reverb_compare(dry["dry_speech"], wets["dry_speech"], FS, DEMO_RT60,
                                 "Часть Б: речь до и после реверберации", figs_dir / "reverb_compare_speech.png"),
        "Речь до и после реверберации: осциллограммы, спектры, спектрограммы в одинаковых масштабах")
    grid = {rt: proc.reverberate(dry["dry_speech"], proc.synth_ir(FS, rt, 19)) for rt in (0.3, 0.9, 1.8)}
    F["grid"] = Figure(plots.fig_spectrogram_grid(dry["dry_speech"], grid, FS, "Спектрограммы речи при разных RT60",
                                                  figs_dir / "spectrogram_grid_speech.png"),
                       "Спектрограммы речи при разных RT60 (одна шкала уровней)")
    F["clean"] = Figure(plots.fig_set_vs_measured(rows, figs_dir / "rt60_set_vs_measured.png"),
                        "Заданное и измеренное RT60 по точной ИХ: T20, T30, EDT")
    F["noise"] = Figure(plots.fig_noise_comp(rows, figs_dir / "noise_compensation.png"),
                        "Влияние шума в ИХ и эффект компенсации")
    F["deconv"] = Figure(plots.fig_deconv(rows, figs_dir / "deconvolution_heatmaps.png"),
                         "Измерение по записи: ошибка T20 при разных ε и SNR записи")
    F["decay"] = Figure(plots.fig_decay_method(rows, figs_dir / "decay_method.png"),
                        "Оценка по спаду после остановки шумового импульса: разброс по реализациям")
    F["bands"] = Figure(plots.fig_bands(rows, figs_dir / "octave_bands.png"),
                        "RT60 по октавным полосам: заданное и измеренное")
    F["timing"] = Figure(plots.fig_timing(rows, figs_dir / "convolution_time.png"), "Время свёртки")

    for name, w in wets.items():  # результаты в WAV
        write_wav(snd_dir / f"{name}_reverb_rt{DEMO_RT60:g}.wav", FS, w)
    write_wav(snd_dir / f"ir_rt{DEMO_RT60:g}.wav", FS, h_demo / np.max(np.abs(h_demo)) * 0.9)
    for rt, w in grid.items():
        write_wav(snd_dir / f"dry_speech_reverb_rt{rt:g}.wav", FS, w)

    sections = [
        Section("1. Часть А: исходные сигналы",
                "Три синтетических «сухих» сигнала (без реверберации, 16 кГц, 16 бит): модель речи, щипковая "
                "струна и шумовой импульс. Для синтетики известен эталон, поэтому заданное и измеренное RT60 "
                "можно сравнить числами.", [tabs["signals"]], [F["signals"], F["overview"]]),
        Section("2. Импульсная характеристика и кривая Шрёдера",
                "ИХ помещения: белый шум с экспоненциальной огибающей, амплитуда падает на 60 дБ за RT60 "
                "секунд. Время реверберации измеряется по кривой Шрёдера — обратному интегралу квадрата ИХ: "
                "по наклону прямой на участках −5…−25 дБ (T20) и −5…−35 дБ (T30) и по раннему спаду 0…−10 дБ (EDT).",
                [], [F["irdecay"], F["family"]]),
        Section("3. Часть Б: реверберация свёрткой",
                "", [tabs["reverb_demo"]], [F["compare"], F["grid"]]),
        Section("4. Фильтры", "Октавные фильтры используются для ИХ с разным RT60 по частотам.",
                [tabs["filters"]], [F["bank"]]),
        Section("5. Часть В: точность измерения RT60",
                "Каждое заданное RT60 проверено на 10 независимых реализациях случайной ИХ.",
                [tabs["rt60_clean"]], [F["clean"]]),
        Section("6. Шум в измеренной ИХ", "", [tabs["noise"]], [F["noise"]]),
        Section("7. Измерение по записи: деконволюция",
                "ИХ восстанавливается по паре «сухой — реверберированный» сигнал регуляризованным делением "
                "спектров; затем применяется метод Шрёдера. Качество измерения определяется возбуждающим сигналом: "
                "речь и шумовой импульс широкополосны, и ИХ восстанавливается с ошибкой в единицы процентов; "
                "у щипковой струны спектр состоит из узких гармоник, между ними |X|² ≈ 0, ИХ там не определена, "
                "и при длинной реверберации (RT60 ≥ 1,2 с) ошибка велика. Шумовой импульс ограничен полосой 6 кГц, "
                "поэтому ему нужна более сильная регуляризация. Оптимальное ε зависит от сигнала и шума.",
                [tabs["deconv_summary"], tabs["deconv"]],
                [F["deconv"]]),
        Section("8. Оценка по спаду записи", "", [tabs["decay"]], [F["decay"]]),
        Section("9. Октавные полосы", "", [tabs["bands"]], [F["bands"]]),
        Section("10. Время вычислений", "", [tabs["timing"]], [F["timing"]]),
    ]
    return rows, sections
