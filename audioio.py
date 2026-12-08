"""Ввод-вывод звука: чтение и запись WAV, проверка файлов, поиск входных данных."""
from __future__ import annotations

import struct
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.io import wavfile

from errors import AudioIOError

SUPPORTED_EXT = (".wav",)
LONG_FILE_SECONDS = 600.0  # дольше — предупреждение и свёртка блоками


def warn(message: str) -> None:
    """Печатает предупреждение в stderr (не прерывая работу)."""
    print(f"Предупреждение: {message}", file=sys.stderr)


@dataclass(frozen=True)
class WavInfo:
    """Параметры файла, прочитанные из заголовка."""

    path: Path
    fs: int
    bits: int
    channels: int
    n_samples: int
    sample_type: str  # PCM или IEEE float

    @property
    def duration(self) -> float:
        """Длительность, с."""
        return self.n_samples / self.fs


def _header_format(path: Path) -> tuple[int, int]:
    """Читает из заголовка RIFF код формата и разрядность (бит на отсчёт)."""
    with path.open("rb") as fh:
        head = fh.read(12)
        if len(head) < 12 or head[:4] != b"RIFF" or head[8:12] != b"WAVE":
            raise AudioIOError(f"{path.name}: это не WAV-файл (нет заголовка RIFF/WAVE)")
        while True:
            chunk = fh.read(8)
            if len(chunk) < 8:
                raise AudioIOError(f"{path.name}: в заголовке нет блока fmt")
            cid, size = chunk[:4], struct.unpack("<I", chunk[4:])[0]
            if cid == b"fmt ":
                fmt = fh.read(size)
                tag, _, _, _, _, bits = struct.unpack("<HHIIHH", fmt[:16])
                if tag == 0xFFFE and size >= 26:  # WAVE_FORMAT_EXTENSIBLE
                    tag = struct.unpack("<H", fmt[24:26])[0]
                return tag, bits
            fh.seek(size + (size & 1), 1)


def read_wav(path: str | Path, mono: bool = True) -> tuple[int, np.ndarray, WavInfo]:
    """Читает WAV любой разрядности; возвращает (fs, сигнал float64 в −1…1, параметры).

    Многоканальный файл сводится в моно усреднением каналов (mono=True).
    """
    p = Path(path)
    if not p.is_file():
        raise AudioIOError(f"файл не найден: {p}")
    if p.suffix.lower() not in SUPPORTED_EXT:
        raise AudioIOError(f"неподдерживаемый формат «{p.suffix}» ({p.name}); допустим только WAV")
    if p.stat().st_size == 0:
        raise AudioIOError(f"файл пуст: {p}")
    tag, bits = _header_format(p)
    try:
        fs, data = wavfile.read(str(p))
    except Exception as exc:  # повреждённый файл или экзотический формат
        raise AudioIOError(f"не удалось прочитать {p.name}: {exc}") from exc
    if data.size == 0:
        raise AudioIOError(f"в файле {p.name} нет отсчётов")
    channels = 1 if data.ndim == 1 else data.shape[1]
    x = data.astype(np.float64)
    if np.issubdtype(data.dtype, np.integer):
        if data.dtype == np.uint8:  # 8-битный WAV хранится без знака
            x = (x - 128.0) / 128.0
        else:
            x /= float(np.iinfo(data.dtype).max)
    if mono and x.ndim == 2:
        x = x.mean(axis=1)
    info = WavInfo(p, int(fs), int(bits), channels, data.shape[0], "IEEE float" if tag == 3 else "PCM")
    if info.duration > LONG_FILE_SECONDS:
        warn(f"{p.name}: {info.duration / 60:.1f} мин — свёртка будет выполняться блоками, "
             f"в памяти ≈ {x.nbytes / 1e6:.0f} МБ")
    return int(fs), x, info


def write_wav(path: str | Path, fs: int, x: np.ndarray, bits: int = 16) -> Path:
    """Записывает сигнал в WAV (16-бит PCM или 32-бит float).

    При выходе за полную шкалу сигнал нормализуется к 0,99 с предупреждением:
    ограничение без предупреждения исказило бы результат.
    """
    p = Path(path)
    if bits not in (16, 32):
        raise AudioIOError("поддерживается запись 16 бит (PCM) или 32 бит (float)")
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak > 1.0:
        warn(f"{p.name}: пик {peak:.3f} выше полной шкалы — сигнал нормализован к 0,99")
        x = x * (0.99 / peak)
    p.parent.mkdir(parents=True, exist_ok=True)
    data = np.round(x * 32767).astype(np.int16) if bits == 16 else x.astype(np.float32)
    wavfile.write(str(p), int(fs), data)
    return p


def collect_inputs(path: str | Path) -> list[Path]:
    """Файл → список из одного файла; каталог → все WAV каталога (непустой)."""
    p = Path(path)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.is_file() and f.suffix.lower() in SUPPORTED_EXT)
        if not files:
            raise AudioIOError(f"в каталоге {p} нет файлов WAV")
        return files
    if p.is_file():
        read_wav(p)  # проверка формата и читаемости заранее
        return [p]
    raise AudioIOError(f"путь не найден: {p}")


def out_path(out_dir: str | Path, src_stem: str, stage: str, ext: str) -> Path:
    """Имя файла результата: ``<имя исходного>_<этап>.<расширение>``."""
    return Path(out_dir) / f"{src_stem}_{stage}{ext}"
