"""Небольшие помощники для агрегации строк результатов (без pandas)."""
from __future__ import annotations

import math
from typing import Any, Iterable, Sequence

Row = dict[str, Any]


def select(rows: Iterable[Row], **conds: Any) -> list[Row]:
    """Строки, у которых все поля равны заданным значениям (числа сравниваются с допуском)."""
    out = []
    for r in rows:
        ok = True
        for k, v in conds.items():
            rv = r.get(k)
            if isinstance(v, float) or isinstance(rv, float):
                try:
                    ok = math.isclose(float(rv), float(v), abs_tol=1e-9)
                except (TypeError, ValueError):
                    ok = False
            else:
                ok = rv == v
            if not ok:
                break
        if ok:
            out.append(r)
    return out


def mean(values: Sequence[float]) -> float:
    """Среднее (nan для пустой последовательности)."""
    return sum(values) / len(values) if values else float("nan")


def std(values: Sequence[float]) -> float:
    """Выборочное СКО по генеральной формуле (nan для пустой последовательности)."""
    if not values:
        return float("nan")
    m = mean(values)
    return math.sqrt(sum((v - m) ** 2 for v in values) / len(values))


def metric_mean(rows: Iterable[Row], metric: str) -> float:
    """Среднее значение метрики по строкам."""
    return mean([float(r[metric]) for r in rows])


def ordered_unique(rows: Iterable[Row], key: str) -> list[Any]:
    """Уникальные значения поля в порядке первого появления."""
    seen: list[Any] = []
    for r in rows:
        if r[key] not in seen:
            seen.append(r[key])
    return seen
