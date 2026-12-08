"""Запись таблиц результатов в CSV (nan записывается пустой ячейкой)."""
from __future__ import annotations

import csv
import math
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence


def write_rows(path: str | Path, rows: Iterable[Mapping[str, Any]], fieldnames: Sequence[str]) -> Path:
    """Записывает словари в CSV (UTF-8, запятая); nan и inf сохраняются как «» и «inf»."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    with p.open("w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(fieldnames), extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if isinstance(v, float) and math.isnan(v)
                            else round(v, 6) if isinstance(v, float) and math.isfinite(v) else v)
                        for k, v in r.items()})
    return p
