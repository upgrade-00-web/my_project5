"""Таблицы (CSV + Markdown) и сборка итогового отчёта results/REPORT.md."""
from __future__ import annotations

import csv
import math
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Sequence


@dataclass
class Table:
    """Таблица результатов. ``best`` — {столбец: 'max'|'min'}: лучшая ячейка выделяется жирным."""

    name: str
    title: str
    headers: list[str]
    rows: list[list]
    digits: int = 3
    best: dict[str, str] = field(default_factory=dict)
    note: str = ""
    col_digits: dict[str, int] = field(default_factory=dict)  # знаков после запятой по столбцам


@dataclass
class Figure:
    """График: путь к PNG и подпись."""

    path: Path
    caption: str


@dataclass
class Section:
    """Раздел отчёта: текст, таблицы, графики."""

    title: str
    text: str = ""
    tables: list[Table] = field(default_factory=list)
    figures: list[Figure] = field(default_factory=list)


def _fmt(value: object, digits: int) -> str:
    """Форматирует ячейку: числа — с фиксированным числом знаков, inf — «∞»."""
    if isinstance(value, bool):
        return "да" if value else "нет"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        if math.isinf(value):
            return "∞"
        if math.isnan(value):
            return "—"
        return f"{value:.{digits}f}"
    return str(value)


def _best_rows(table: Table) -> dict[int, set[int]]:
    """Для каждого столбца из ``best`` — индексы строк с лучшим значением."""
    marks: dict[int, set[int]] = {}
    for col_name, mode in table.best.items():
        if col_name not in table.headers:
            continue
        j = table.headers.index(col_name)
        vals = [(i, r[j]) for i, r in enumerate(table.rows)
                if isinstance(r[j], (int, float)) and not isinstance(r[j], bool) and not math.isnan(r[j])]
        if not vals:
            continue
        target = max(v for _, v in vals) if mode == "max" else min(v for _, v in vals)
        marks[j] = {i for i, v in vals if v == target}
    return marks


def table_markdown(table: Table) -> str:
    """Markdown-представление таблицы."""
    marks = _best_rows(table)
    lines = ["| " + " | ".join(h.replace("|", "\\|") for h in table.headers) + " |",
             "|" + "|".join(["---"] * len(table.headers)) + "|"]
    for i, row in enumerate(table.rows):
        cells = []
        for j, v in enumerate(row):
            digits = table.col_digits.get(table.headers[j], table.digits)
            text = _fmt(v, digits).replace("|", "\\|")
            if i in marks.get(j, ()):
                text = f"**{text}**"
            cells.append(text)
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def write_table(table: Table, out_dir: Path) -> None:
    """Сохраняет таблицу в ``<name>.csv`` и ``<name>.md``."""
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / f"{table.name}.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(table.headers)
        for row in table.rows:
            writer.writerow([round(v, 6) if isinstance(v, float) and math.isfinite(v) else v for v in row])
    md = f"**{table.title}**\n\n{table_markdown(table)}\n"
    if table.note:
        md += f"\n*{table.note}*\n"
    (out_dir / f"{table.name}.md").write_text(md, encoding="utf-8")


def build_report(sections: Sequence[Section], out_path: Path, title: str, intro: str = "") -> Path:
    """Собирает единый Markdown-отчёт с таблицами и ссылками на графики."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    parts = [f"# {title}\n"]
    if intro:
        parts.append(intro.strip() + "\n")
    t_no = f_no = 0
    for sec in sections:
        parts.append(f"\n## {sec.title}\n")
        if sec.text:
            parts.append(sec.text.strip() + "\n")
        for tab in sec.tables:
            t_no += 1
            parts.append(f"\n**Таблица {t_no}. {tab.title}**\n\n{table_markdown(tab)}\n")
            if tab.note:
                parts.append(f"\n*{tab.note}*\n")
        for fig in sec.figures:
            f_no += 1
            rel = os.path.relpath(fig.path, out_path.parent).replace("\\", "/")
            parts.append(f"\n![{fig.caption}]({rel})\n\n*Рис. {f_no}. {fig.caption}*\n")
    out_path.write_text("\n".join(parts), encoding="utf-8")
    return out_path
