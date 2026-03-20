from __future__ import annotations

import math
from typing import Any


def _safe_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int:
    try:
        if value is None or value == "":
            return 0
        return int(float(value))
    except (TypeError, ValueError):
        return 0


def classify_coverage(services_count: int) -> str:
    if services_count == 0:
        return "gap"
    if services_count <= 2:
        return "limited"
    if services_count <= 5:
        return "moderate"
    return "strong"


def compute_accessibility_score(services_count: int, nearest_distance_m: float | None) -> int:
    """
    Simple business-friendly score from 0 to 100.
    Higher count + shorter distance = better score.
    """
    if services_count <= 0 or nearest_distance_m is None:
        return 0

    score = (services_count * 15) + max(0, 40 - (nearest_distance_m / 50))
    return min(100, round(score))


def enrich_summary_row(row: dict[str, Any]) -> dict[str, Any]:
    """
    Enrich one aggregated summary row.
    Expected columns:
      - radius_m
      - services_count
      - nearest_distance_m
    """
    radius_m = _safe_float(row.get("radius_m")) or 0.0
    services_count = _safe_int(row.get("services_count"))
    nearest_distance_m = _safe_float(row.get("nearest_distance_m"))

    radius_km = radius_m / 1000 if radius_m else 0.0
    row["radius_km"] = round(radius_km, 3)

    row["nearest_distance_km"] = (
        round(nearest_distance_m / 1000, 3) if nearest_distance_m is not None else None
    )

    area_sqkm = math.pi * (radius_km ** 2) if radius_km > 0 else 0.0
    row["service_density_per_sqkm"] = (
        round(services_count / area_sqkm, 3) if area_sqkm > 0 else 0.0
    )

    row["coverage_status"] = classify_coverage(services_count)
    row["accessibility_score"] = compute_accessibility_score(
        services_count, nearest_distance_m
    )

    return row


def enrich_summary_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [enrich_summary_row(r) for r in rows]