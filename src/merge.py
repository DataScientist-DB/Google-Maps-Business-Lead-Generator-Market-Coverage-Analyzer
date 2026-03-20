from __future__ import annotations

from typing import Any, Dict, List, Tuple, DefaultDict
from collections import defaultdict


def _to_float(x: Any) -> float | None:
    try:
        if x is None:
            return None
        return float(x)
    except Exception:
        return None


def coord_key(lat: float, lon: float, precision: int = 5) -> str:
    """
    Stable coordinate key for joining anchor results.
    precision=5 ~ 1.1m at equator (good enough to join).
    """
    return f"{round(float(lat), precision)},{round(float(lon), precision)}"


def _anchor_latlon(row: Dict[str, Any]) -> Tuple[float | None, float | None]:
    """
    Actor #5 may output either:
      - anchor_lat / anchor_lon
      - lat / lon
    """
    lat = _to_float(row.get("anchor_lat"))
    lon = _to_float(row.get("anchor_lon"))

    if lat is None or lon is None:
        lat = _to_float(row.get("lat"))
        lon = _to_float(row.get("lon"))

    # some variants use lng
    if lat is None or lon is None:
        lat = _to_float(row.get("lat"))
        lon = _to_float(row.get("lng"))

    return lat, lon


def index_catchment_rows(rows: List[Dict[str, Any]], precision: int = 5) -> Dict[str, List[Dict[str, Any]]]:
    """
    Index Actor #5 dataset rows by anchor coordinates.
    """
    idx: DefaultDict[str, List[Dict[str, Any]]] = defaultdict(list)
    for r in rows or []:
        if not isinstance(r, dict):
            continue
        lat, lon = _anchor_latlon(r)
        if lat is None or lon is None:
            continue
        idx[coord_key(lat, lon, precision=precision)].append(r)
    return dict(idx)


def _norm_cat(cat: Any) -> str:
    """
    Normalize category field (pharmacy, post_office, etc.) into safe column token.
    """
    s = str(cat or "").strip().lower()
    s = s.replace(" ", "_")
    s = s.replace("-", "_")
    return s


def flatten_catchment(rows: List[Dict[str, Any]]) -> Dict[str, Any]:
    """
    Convert Actor #5 per-anchor rows into wide columns like:
      catchment_500m_pharmacy_count
      catchment_500m_pharmacy_adequate

    Tries to use:
      radius_m, category_id, category_name, count, adequate (or coverage_any_adequate)
    """
    out: Dict[str, Any] = {}
    if not rows:
        return out

    # helpful totals (optional)
    # If your Actor #5 produces these fields, keep them:
    totals = {
        "services_total_all": 0,
        "coverage_any_adequate": False,
    }

    for r in rows:
        if not isinstance(r, dict):
            continue

        radius = r.get("radius_m")
        try:
            radius_i = int(radius)
        except Exception:
            continue

        cat = r.get("category_id") or r.get("category") or r.get("category_name")
        cat_norm = _norm_cat(cat)
        if not cat_norm:
            continue

        # count field may vary by version
        cnt = r.get("count")
        if cnt is None:
            cnt = r.get("services_count")
        if cnt is None:
            cnt = r.get("num_results")
        try:
            cnt_i = int(cnt) if cnt is not None else 0
        except Exception:
            cnt_i = 0

        # adequate field may vary
        adequate = r.get("adequate")
        if adequate is None:
            adequate = r.get("is_adequate")
        if adequate is None:
            adequate = r.get("coverage_any_adequate")
        adequate_b = bool(adequate)

        out[f"catchment_{radius_i}m_{cat_norm}_count"] = cnt_i
        out[f"catchment_{radius_i}m_{cat_norm}_adequate"] = adequate_b

        # accumulate totals
        totals["services_total_all"] += cnt_i
        totals["coverage_any_adequate"] = totals["coverage_any_adequate"] or adequate_b

    out.update(totals)
    return out
