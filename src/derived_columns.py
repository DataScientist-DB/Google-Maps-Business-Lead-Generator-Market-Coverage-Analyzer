from __future__ import annotations

from typing import Any


CATEGORY_GROUP_LABELS = {
    "FOOD & BEVERAGE": "Food & Beverage",
    "DAILY RETAIL": "Daily Retail",
    "HEALTH": "Health Services",
    "EDUCATION": "Education",
    "BEAUTY": "Beauty & Wellness",
    "PROFESSIONAL / OFFICE": "Professional Offices",
    "PROFESSIONAL/OFFICE": "Professional Offices",
}


def _safe_float(value: Any) -> float | None:
    try:
        if value is None or value == "":
            return None
        return float(value)
    except (TypeError, ValueError):
        return None


def _safe_int(value: Any) -> int | None:
    try:
        if value is None or value == "":
            return None
        return int(float(value))
    except (TypeError, ValueError):
        return None


def _build_radius_bucket(radius_m: int | None) -> str | None:
    if radius_m is None:
        return None
    if radius_m <= 300:
        return "0–300 m"
    if radius_m <= 500:
        return "300–500 m"
    if radius_m <= 1000:
        return "500–1000 m"
    if radius_m <= 1500:
        return "1.0–1.5 km"
    if radius_m <= 2000:
        return "1.5–2.0 km"
    return f"<= {radius_m} m"


def _infer_poi_type(category_name: str, category_group_name: str) -> str:
    c = (category_name or "").strip().lower()
    g = (category_group_name or "").strip().lower()

    if any(x in c for x in ["fast food", "restaurant", "cafe", "bar", "pub", "bakery"]):
        return "food_service"
    if any(x in c for x in ["supermarket", "convenience store", "grocery", "retail"]):
        return "retail"
    if any(x in c for x in ["clinic", "hospital", "dentist", "pharmacy"]):
        return "healthcare"
    if any(x in c for x in ["school", "kindergarten", "university"]):
        return "education"
    if any(x in c for x in ["hairdresser", "beauty", "spa"]):
        return "beauty_wellness"
    if any(x in c for x in ["lawyer", "accountant", "office", "company office", "real estate office"]):
        return "professional_service"

    if "food" in g or "beverage" in g:
        return "food_service"
    if "retail" in g:
        return "retail"
    if "health" in g:
        return "healthcare"
    if "education" in g:
        return "education"
    if "beauty" in g:
        return "beauty_wellness"
    if "office" in g or "professional" in g:
        return "professional_service"

    return "service"


def enrich_poi_record(record: dict[str, Any]) -> dict[str, Any]:
    """
    Enrich one raw POI/business record with derived columns.
    """
    distance_m = _safe_float(record.get("distance_m"))
    radius_m = _safe_int(record.get("radius_m"))
    category_group_name = str(record.get("category_group_name") or "").strip()
    category_name = str(record.get("category_name") or "").strip()

    record["distance_km"] = round(distance_m / 1000, 3) if distance_m is not None else None
    record["radius_bucket"] = _build_radius_bucket(radius_m)
    record["category_group_label"] = CATEGORY_GROUP_LABELS.get(
        category_group_name, category_group_name or None
    )
    record["poi_type"] = _infer_poi_type(category_name, category_group_name)

    return record


def enrich_poi_records(records: list[dict[str, Any]]) -> list[dict[str, Any]]:
    return [enrich_poi_record(r) for r in records]