"""Интерфейс командной строки (argparse).

Примеры::

    python main.py --method benchmark                       # весь эксперимент: CSV, таблицы, графики
    python main.py --method reverb  --input sounds/dry_speech.wav --output results --rt60 1.2
    python main.py --method reverb  --input sounds --ir-model banded --band-rt60 1.6,1.5,1.3,1.1,0.8,0.5
    python main.py --method measure --input results/dry_speech_reverb.wav --dry sounds/dry_speech.wav
    python main.py --method info    --input sounds/dry_guitar.wav
"""
from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path
from typing import Sequence

import numpy as np
from scipy import signal

import metrics
import plots
import processing as proc
from audioio import collect_inputs, out_path, read_wav, warn, write_wav
from errors import AudioIOError, LabError, ParameterError
from experiments import CSV_COLUMNS, run_benchmark
from report import build_report
from stats import mean

METHODS = ("benchmark", "reverb", "measure", "info")
VERSION = "1.0.0"


def build_parser() -> argparse.ArgumentParser:
    """Создаёт разборщик аргументов."""
    p = argparse.ArgumentParser(
        prog="main.py",
        description="Лабораторная № 19. Обработка звука. Вариант 11: реверберация свёрткой с синтетической ИХ "
                    "заданного RT60 и оценка RT60 по кривой Шрёдера.")
    p.add_argument("--input", default="sounds", help="файл WAV или каталог с WAV (по умолчанию sounds)")
    p.add_argument("--output", default="results", help="каталог результатов (по умолчанию results)")
    p.add_argument("--method", choices=METHODS, default="benchmark",
                   help="benchmark — все эксперименты (CSV, таблицы, графики, отчёт); reverb — добавить "
                        "реверберацию и измерить RT60; measure — измерить RT60 по записи; info — только анализ сигнала")
    g = p.add_argument_group("реверберация")
    g.add_argument("--rt60", type=float, default=1.2, help="заданное RT60, с (0,05…20; по умолчанию 1,2)")
    g.add_argument("--ir-model", choices=("exp", "banded"), default="exp",
                   help="exp — один RT60; banded — свой RT60 в октавных полосах 125…4000 Гц")
    g.add_argument("--band-rt60", default="1.6,1.5,1.3,1.1,0.8,0.5",
                   help="для banded: шесть значений RT60 через запятую (полосы 125…4000 Гц)")
    g.add_argument("--direct", type=float, default=4.0, help="амплитуда прямого звука в ИХ (по умолчанию 4)")
    g.add_argument("--mix", type=float, default=1.0, help="доля реверберации 0…1 (1 — полностью «мокрый» сигнал)")
    m = p.add_argument_group("измерение RT60")
    m.add_argument("--dry", help="сухой сигнал (WAV) для оценки ИХ деконволюцией")
    m.add_argument("--is-ir", action="store_true", help="входные файлы — импульсные характеристики")
    m.add_argument("--eps", type=float, default=1e-5, help="регуляризация деконволюции (по умолчанию 1e-5)")
    m.add_argument("--fit", choices=("t20", "t30", "edt"), default="t20", help="основная оценка RT60")
    m.add_argument("--no-noise-comp", action="store_true", help="отключить компенсацию шума в кривой Шрёдера")
    p.add_argument("--seed", type=int, default=19, help="seed генератора случайных чисел (по умолчанию 19)")
    p.add_argument("--quiet", action="store_true", help="не печатать ход работы")
    p.add_argument("--version", action="version", version=f"%(prog)s {VERSION}")
    return p


def _log(quiet: bool):
    """Функция вывода хода работы."""
    return (lambda *_: None) if quiet else print


def _fmt(v: float) -> str:
    """Секунды или «не определено»."""
    return "не определено" if math.isnan(v) else f"{v:.3f} с"


def describe_signal(x: np.ndarray, fs: int, info) -> str:
    """Текстовый отчёт о параметрах сигнала (часть А): формат, уровни, перегрузка, спектр."""
    peaks = metrics.spectral_peaks(x, fs, 5)
    lines = [
        f"Файл: {info.path.name}",
        f"Частота дискретизации: {info.fs} Гц", f"Разрядность: {info.bits} бит ({info.sample_type})",
        f"Число каналов: {info.channels}" + (" (сведены в моно усреднением)" if info.channels > 1 else ""),
        f"Длительность: {info.duration:.3f} с ({info.n_samples} отсчётов)",
        f"Пиковый уровень: {metrics.peak_db(x):.1f} дБFS", f"Уровень RMS: {metrics.rms_db(x):.1f} дБFS",
        f"Пик-фактор: {metrics.crest_factor(x):.2f}",
        f"Перегрузка (отсчётов на полной шкале): {metrics.clipped_samples(x)}",
        f"Полоса, содержащая 95 % энергии: до {metrics.bandwidth_hz(x, fs):.0f} Гц",
        "Главные пики спектра (окно Ханна): " + (", ".join(f"{f:.0f} Гц ({l:.0f} дБ)" for f, l in peaks) or "нет"),
    ]
    return "\n".join(lines) + "\n"


def _write_info(path: Path, x: np.ndarray, fs: int, info, out: Path, log) -> None:
    """Сохраняет параметры сигнала (txt) и обзорный график."""
    out_path(out, path.stem, "info", ".txt").parent.mkdir(parents=True, exist_ok=True)
    text = describe_signal(x, fs, info)
    out_path(out, path.stem, "info", ".txt").write_text(text, encoding="utf-8")
    plots.fig_overview(x, fs, f"Анализ сигнала {path.name}", out_path(out, path.stem, "overview", ".png"))
    log(text.rstrip())


def _parse_bands(text: str) -> list[float]:
    """Разбирает строку из шести значений RT60."""
    try:
        vals = [float(v) for v in text.split(",")]
    except ValueError as exc:
        raise ParameterError(f"--band-rt60: нужны числа через запятую, получено «{text}»") from exc
    if len(vals) != len(proc.OCTAVE_CENTERS):
        raise ParameterError(f"--band-rt60: нужно {len(proc.OCTAVE_CENTERS)} значений")
    return vals


def run_info(files: list[Path], a: argparse.Namespace, log) -> list[dict]:
    """Метод info: часть А для каждого файла."""
    for p in files:
        fs, x, info = read_wav(p)
        _write_info(p, x, fs, info, Path(a.output), log)
    return []


def run_reverb(files: list[Path], a: argparse.Namespace, log) -> list[dict]:
    """Метод reverb: реверберация свёрткой и измерение заданного/измеренного RT60."""
    out, rows = Path(a.output), []
    for p in files:
        fs, x, info = read_wav(p)
        _write_info(p, x, fs, info, out, log)
        if a.ir_model == "banded":
            bands = _parse_bands(a.band_rt60)
            h, rt_ref = proc.synth_ir_banded(fs, bands, a.seed, a.direct), mean(bands)
        else:
            h, rt_ref = proc.synth_ir(fs, a.rt60, a.seed, a.direct), a.rt60
        long = info.duration > 600
        wet, sec = metrics.timed(proc.reverberate, x, h, a.mix, True, long)
        write_wav(out_path(out, p.stem, "reverb", ".wav"), fs, wet)
        write_wav(out_path(out, p.stem, "ir", ".wav"), fs, h / np.max(np.abs(h)) * 0.9)
        est = proc.estimate_rt60(h, fs, not a.no_noise_comp)
        h_dec = proc.estimate_ir_deconv(signal.fftconvolve(x, h), x, fs, a.eps)
        est_dec = proc.estimate_rt60(h_dec, fs, not a.no_noise_comp)
        title = f"{p.name}: реверберация, RT60 = {rt_ref:g} с" if a.ir_model == "exp" else f"{p.name}: полосовая ИХ"
        plots.fig_reverb_compare(x, wet, fs, rt_ref, title, out_path(out, p.stem, "reverb_compare", ".png"))
        if a.ir_model == "exp":
            plots.fig_ir_edc(h, fs, a.rt60, est, out_path(out, p.stem, "schroeder", ".png"))
        log(f"{p.name}: длина {x.size / fs:.2f} → {wet.size / fs:.2f} с, свёртка {sec * 1000:.1f} мс; "
            f"RMS {metrics.rms_db(x):.1f} → {metrics.rms_db(wet):.1f} дБFS")
        if a.ir_model == "exp":
            log(f"  заданное RT60 = {a.rt60:g} с; по ИХ: T20 = {_fmt(est['t20'])}, T30 = {_fmt(est['t30'])}, "
                f"EDT = {_fmt(est['edt'])}; по записи (деконволюция): T20 = {_fmt(est_dec['t20'])}")
        else:
            res = proc.octave_band_rt60(h, fs, noise_comp=not a.no_noise_comp)
            for r, s in zip(res, bands):
                log(f"  полоса {r['band_hz']:>5.0f} Гц: заданное {s:.2f} с, T20 = {_fmt(r['t20'])}, T30 = {_fmt(r['t30'])}")
        for name, e in (("t20", est["t20"]), ("t30", est["t30"]), ("edt", est["edt"]),
                        ("t20_deconv", est_dec["t20"])):
            err_s, err_pct = metrics.rt60_error(e, rt_ref)
            rows.append({"experiment": "reverb", "file": p.name, "method": "schroeder",
                         "params": f"model={a.ir_model} mix={a.mix:g} direct={a.direct:g} seed={a.seed}",
                         "seed": a.seed, "rt60_set": rt_ref, "estimator": name, "rt60_meas": e,
                         "err_s": err_s, "err_pct": err_pct, "time_ms": round(sec * 1000, 3)})
    return rows


def run_measure(files: list[Path], a: argparse.Namespace, log) -> list[dict]:
    """Метод measure: оценка RT60 по ИХ (--is-ir), по паре с сухим сигналом (--dry) или по спаду записи."""
    out, rows = Path(a.output), []
    dry = read_wav(a.dry)[1] if a.dry else None
    for p in files:
        fs, x, info = read_wav(p)
        _write_info(p, x, fs, info, out, log)
        comp = not a.no_noise_comp
        if a.is_ir:
            h, how = x, "по импульсной характеристике"
        elif dry is not None:
            h, how = proc.estimate_ir_deconv(x, dry, fs, a.eps), f"по паре с сухим сигналом (ε = {a.eps:g})"
        else:
            t_stop = proc.find_last_offset(x, fs)
            warn(f"{p.name}: сухой сигнал не задан — оценка по спаду после t = {t_stop:.2f} с (приблизительная)")
            h, how = x[int(t_stop * fs):], f"по спаду после остановки звука (t = {t_stop:.2f} с)"
        est = proc.estimate_rt60(h, fs, comp)
        plots.fig_ir_edc(h, fs, a.rt60, est, out_path(out, p.stem, "schroeder", ".png"))
        log(f"{p.name}: {how}: T20 = {_fmt(est['t20'])}, T30 = {_fmt(est['t30'])}, EDT = {_fmt(est['edt'])}")
        main_v = est[a.fit]
        for name in ("t20", "t30", "edt"):
            err_s, err_pct = metrics.rt60_error(est[name], a.rt60)
            rows.append({"experiment": "measure", "file": p.name, "method": how, "params": f"eps={a.eps:g}",
                         "rt60_set": a.rt60, "estimator": name, "rt60_meas": est[name],
                         "err_s": err_s, "err_pct": err_pct})
        log(f"  основная оценка ({a.fit.upper()}): {_fmt(main_v)}; отклонение от --rt60 = {a.rt60:g} с: "
            f"{metrics.rt60_error(main_v, a.rt60)[1]:+.1f} %")
    return rows


def run(a: argparse.Namespace) -> int:
    """Выполняет выбранный метод."""
    log = _log(a.quiet)
    out = Path(a.output)
    if a.method == "benchmark":
        sounds = Path(a.input)
        if not sounds.is_dir():
            raise AudioIOError(f"для benchmark --input должен быть каталогом со звуками: {sounds}")
        log(f"Метод benchmark: сигналы из {sounds} → {out}")
        rows, sections = run_benchmark(sounds, out / "benchmark", log)
        from io_csv import write_rows
        write_rows(out / "experiments.csv", rows, CSV_COLUMNS)
        report = build_report(
            sections, out / "REPORT.md", "Лабораторная № 19. Вариант 11: реверберация и оценка RT60 по Шрёдеру",
            "Отчёт сформирован автоматически: `python main.py --method benchmark`. Все числа воспроизводимы "
            "(фиксированные seed); CSV всех прогонов — `results/experiments.csv`.")
        log(f"Готово. Отчёт: {report}")
        return 0
    files = collect_inputs(a.input)
    handler = {"reverb": run_reverb, "measure": run_measure, "info": run_info}[a.method]
    if a.method == "reverb":
        proc._check_ir_args(16000, a.rt60, a.direct, 1.5)  # ранняя проверка параметров
    rows = handler(files, a, log)
    if rows:
        from io_csv import write_rows
        csv_path = write_rows(out / f"results_{a.method}.csv", rows, CSV_COLUMNS)
        log(f"Таблица результатов: {csv_path}")
    log(f"Готово. Результаты в {out}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Точка входа; возвращает код возврата (0 — успех, 1 — ожидаемая ошибка)."""
    args = build_parser().parse_args(argv)
    try:
        return run(args)
    except LabError as exc:
        print(f"Ошибка: {exc}", file=sys.stderr)
        return 1
    except KeyboardInterrupt:
        print("Прервано пользователем", file=sys.stderr)
        return 130
