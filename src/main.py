from __future__ import annotations

import csv
import io
import json
import math
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Tuple

from apify import Actor

from .derived_columns import enrich_poi_record
from .summary_metrics import enrich_summary_rows

# =========================
# PATHS
# =========================
SRC_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SRC_DIR.parent
CONFIG_DIR = PROJECT_ROOT / "config"
CATALOG_PATH = CONFIG_DIR / "category_catalog.json"
LOCAL_APIFY_INPUT_PATH = PROJECT_ROOT / "apify_storage" / "key_value_stores" / "default" / "INPUT.json"

# =========================
# DEFAULT TAG FALLBACKS
# =========================
DEFAULT_CATEGORY_TAGS_ANY: Dict[str, List[Dict[str, str]]] = {
    "food_restaurant": [
        {"k": "amenity", "v": "restaurant"},
        {"k": "amenity", "v": "fast_food"},
        {"k": "amenity", "v": "cafe"},
    ],
    "health_pharmacy": [
        {"k": "amenity", "v": "pharmacy"},
        {"k": "shop", "v": "chemist"},
    ],
}

OVERPASS_ENDPOINTS = [
    "https://overpass-api.de/api/interpreter",
    "https://overpass.kumi.systems/api/interpreter",
]

# =========================
# RUNTIME BUDGET HELPERS
# =========================
def build_summary_analytics_rows(metrics_rows: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    rows: List[Dict[str, Any]] = []

    for r in metrics_rows:
        rows.append(
            {
                "radius_m": r.get("radius_m"),
                "category_group_name": r.get("category_group_name"),
                "category_name": r.get("category_name"),
                "services_count": r.get("services_count"),
                "nearest_distance_m": r.get("nearest_distance_m"),
                "density_per_sqkm": r.get("service_density_per_sqkm"),
                "coverage_status": r.get("coverage_status"),
                "accessibility_score": r.get("accessibility_score"),
            }
        )

    return rows


def _deadline(seconds: int) -> float:
    return time.time() + float(max(1, seconds))


def _time_left(deadline: float) -> float:
    return max(0.0, deadline - time.time())


def _should_stop(deadline: float, safety: float = 2.0) -> bool:
    return _time_left(deadline) <= safety


# =========================
# PARSING HELPERS
# =========================
def _to_int(v: Any, default: int = 0) -> int:
    try:
        if v is None:
            return default
        if isinstance(v, bool):
            return default
        if isinstance(v, (int, float)):
            return int(v)
        s = str(v).strip()
        if not s:
            return default
        s2 = "".join(ch for ch in s if ch.isdigit() or ch in "-+")
        return int(s2) if s2 not in ("", "-", "+") else default
    except Exception:
        return default


def _to_float(v: Any, default: float = 0.0) -> float:
    try:
        if v is None:
            return default
        if isinstance(v, (int, float)):
            return float(v)
        s = str(v).strip().replace(",", ".")
        return float(s) if s else default
    except Exception:
        return default


def _coerce_bool(v: Any, default: bool = False) -> bool:
    if v is None:
        return default
    if isinstance(v, bool):
        return v
    if isinstance(v, (int, float)):
        return bool(v)
    s = str(v).strip().lower()
    if s in ("1", "true", "yes", "y", "on"):
        return True
    if s in ("0", "false", "no", "n", "off"):
        return False
    return default


def _as_list(v: Any) -> List[Any]:
    if v is None:
        return []
    if isinstance(v, list):
        return v
    if isinstance(v, dict):
        return [v]
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return []
        if "," in s and not (s.startswith("[") or s.startswith("{")):
            return [x.strip() for x in s.split(",") if x.strip()]
        return [s]
    return [v]


def _dedupe_keep_order(items: List[Any]) -> List[Any]:
    seen = set()
    out = []
    for x in items:
        key = json.dumps(x, sort_keys=True, default=str) if isinstance(x, (dict, list)) else str(x)
        if key in seen:
            continue
        seen.add(key)
        out.append(x)
    return out


def _maybe_json(v: Any, default: Any) -> Any:
    if v is None:
        return default
    if isinstance(v, (list, dict)):
        return v
    if isinstance(v, str):
        s = v.strip()
        if not s:
            return default
        try:
            parsed = json.loads(s)
        except Exception as e:
            Actor.log.warning(f"Failed to parse JSON input; using default. Error: {e}")
            return default
        if isinstance(default, list) and isinstance(parsed, dict):
            return [parsed]
        return parsed
    return default


def _normalize_radii(v: Any) -> List[int]:
    vals = _as_list(v)
    out: List[int] = []
    for x in vals:
        r = _to_int(x, 0)
        if r > 0:
            out.append(int(r))
    return sorted(set(out))


def _normalize_categories(v: Any) -> List[str]:
    vals = _as_list(v)
    out: List[str] = []
    for x in vals:
        s = str(x).strip()
        if s:
            out.append(s)
    return _dedupe_keep_order(out)


def _read_json_file(path: Path, label: str) -> Dict[str, Any]:
    raw_text = path.read_text(encoding="utf-8")
    Actor.log.info(f"[debug] {label} size={path.stat().st_size}")
    Actor.log.info(f"[debug] {label} repr={raw_text!r}")

    if not raw_text.strip():
        raise RuntimeError(f"{label} is empty: {path}")

    try:
        data = json.loads(raw_text)
    except json.JSONDecodeError as e:
        raise RuntimeError(f"{label} is invalid JSON: {e}")

    if not isinstance(data, dict):
        raise RuntimeError(f"{label} must contain a JSON object.")
    return data


# =========================
# GEO HELPERS
# =========================
def haversine_m(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    r = 6371000.0
    phi1 = math.radians(lat1)
    phi2 = math.radians(lat2)
    dphi = math.radians(lat2 - lat1)
    dlmb = math.radians(lon2 - lon1)
    a = math.sin(dphi / 2) ** 2 + math.cos(phi1) * math.cos(phi2) * math.sin(dlmb / 2) ** 2
    return 2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a))


def bbox_from_anchors(
    anchors: List[Dict[str, Any]],
    *,
    max_radius_m: int,
    extra_pad_m: int = 150,
) -> List[float]:
    lats = [float(a["lat"]) for a in anchors]
    lons = [float(a["lon"]) for a in anchors]
    min_lat, max_lat = min(lats), max(lats)
    min_lon, max_lon = min(lons), max(lons)

    pad_m = max(0, int(max_radius_m)) + int(extra_pad_m)

    pad_deg_lat = pad_m / 111_320.0
    mid_lat = (min_lat + max_lat) / 2.0
    cos_lat = max(0.2, abs(math.cos(math.radians(mid_lat))))
    pad_deg_lon = pad_m / (111_320.0 * cos_lat)

    south = min_lat - pad_deg_lat
    north = max_lat + pad_deg_lat
    west = min_lon - pad_deg_lon
    east = max_lon + pad_deg_lon
    return [south, west, north, east]


# =========================
# CSV/XLSX WRITERS
# =========================
def _json_safe(v: Any) -> Any:
    if v is None:
        return None
    if isinstance(v, (str, int, float, bool)):
        return v
    if isinstance(v, (dict, list, tuple)):
        try:
            return json.dumps(v, ensure_ascii=False, separators=(",", ":"), default=str)
        except Exception:
            return str(v)
    return str(v)


def records_to_csv_text(records: List[Dict[str, Any]], *, headers: Optional[List[str]] = None) -> str:
    buf = io.StringIO()
    if records:
        fieldnames = list(records[0].keys())
    else:
        fieldnames = headers or []
        if not fieldnames:
            return ""
    w = csv.DictWriter(buf, fieldnames=fieldnames, extrasaction="ignore")
    w.writeheader()
    for r in records:
        w.writerow(r)
    return buf.getvalue()


def records_to_xlsx_bytes(records: List[Dict[str, Any]], *, headers: Optional[List[str]] = None) -> Optional[bytes]:
    try:
        from openpyxl import Workbook
    except Exception as e:
        Actor.log.warning(f"openpyxl not available, XLSX not created: {e}")
        return None

    wb = Workbook()
    ws = wb.active
    ws.title = "data"

    cols = list(records[0].keys()) if records else (headers or [])
    if not cols:
        out = io.BytesIO()
        wb.save(out)
        return out.getvalue()

    ws.append(cols)
    for r in records:
        ws.append([_json_safe(r.get(c)) for c in cols])

    out = io.BytesIO()
    wb.save(out)
    return out.getvalue()


# =========================
# CATALOG
# =========================
def validate_requested_categories(
    *,
    selected_groups: List[str],
    selected_categories: List[str],
    resolved_categories: List[str],
    categories_map: Dict[str, Dict[str, Any]],
) -> None:
    normalized_groups = {str(x).strip().lower() for x in (selected_groups or []) if str(x).strip()}
    normalized_direct = [str(x).strip() for x in (selected_categories or []) if str(x).strip()]
    resolved_set = set(resolved_categories or [])

    if normalized_groups:
        invalid_group_matches: List[str] = []
        for cid in resolved_categories:
            meta = categories_map.get(cid) or {}
            gid = str(meta.get("group") or "").strip().lower()
            if gid not in normalized_groups:
                invalid_group_matches.append(cid)

        if invalid_group_matches:
            raise ValueError(
                "Resolved categories contain items outside requested group filters. "
                f"requested_groups={sorted(normalized_groups)} invalid_categories={invalid_group_matches}"
            )

    missing_direct = [cid for cid in normalized_direct if cid not in resolved_set]
    if missing_direct:
        raise ValueError(
            "Some requested direct category IDs were not resolved. "
            f"requested_categories={normalized_direct} missing={missing_direct}"
        )


def load_category_catalog() -> Dict[str, Any]:
    if not CATALOG_PATH.exists():
        raise RuntimeError(f"Missing category catalog: {CATALOG_PATH} (create config/category_catalog.json).")
    return json.loads(CATALOG_PATH.read_text(encoding="utf-8"))


def catalog_groups_by_id(catalog: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for g in (catalog.get("groups") or []):
        gid = str(g.get("id") or "").strip()
        if gid:
            out[gid] = g
    return out


def catalog_categories_by_id(catalog: Dict[str, Any]) -> Dict[str, Dict[str, Any]]:
    out: Dict[str, Dict[str, Any]] = {}
    for c in (catalog.get("categories") or []):
        cid = str(c.get("id") or "").strip()
        if cid:
            out[cid] = c
    return out


def expand_groups_to_categories(
    *,
    selected_groups: List[str],
    selected_categories: List[str],
    categories_map: Dict[str, Dict[str, Any]],
) -> List[str]:
    normalized_groups = {str(g).strip().lower() for g in (selected_groups or []) if str(g).strip()}
    normalized_direct = [str(c).strip() for c in (selected_categories or []) if str(c).strip()]

    resolved_from_groups: List[str] = []
    for cid, c in categories_map.items():
        group_id = str(c.get("group") or "").strip().lower()
        if normalized_groups and group_id in normalized_groups:
            resolved_from_groups.append(cid)

    resolved_direct: List[str] = []
    for cid in normalized_direct:
        if cid in categories_map:
            resolved_direct.append(cid)
        else:
            Actor.log.warning(f"Ignoring unknown category id '{cid}' (not in category_catalog.json).")

    final_ids = _dedupe_keep_order(resolved_from_groups + resolved_direct)

    Actor.log.info(
        f"[debug] expand_groups_to_categories groups={sorted(normalized_groups)} "
        f"direct={normalized_direct} resolved={final_ids}"
    )
    return final_ids


def tag_matches_any(tags: Dict[str, Any], tags_any: List[Dict[str, str]]) -> bool:
    tags = tags or {}
    for kv in (tags_any or []):
        k = kv.get("k")
        v = kv.get("v")
        if not k or v is None:
            continue
        if str(tags.get(k) or "") == str(v):
            return True
    return False


# =========================
# OVERPASS HELPERS
# =========================
def _overpass_selector(bbox: List[float], *, k: str, v: Optional[str]) -> str:
    s, w, n, e = bbox
    k = str(k).strip()
    v = None if v is None else str(v).strip()
    if not k:
        return ""

    if (v is None) or (v == "") or (v == "*"):
        return f'nwr["{k}"]({s},{w},{n},{e});'
    if "|" in v:
        return f'nwr["{k}"~"^({v})$"]({s},{w},{n},{e});'
    return f'nwr["{k}"="{v}"]({s},{w},{n},{e});'


def _build_overpass_query_multi(
    bbox: List[float],
    *,
    tags_any: List[Dict[str, str]],
    overpass_timeout: int,
) -> str:
    selectors: List[str] = []
    for kv in (tags_any or []):
        k = (kv.get("k") or "").strip()
        v = kv.get("v")
        if not k:
            continue
        selectors.append(_overpass_selector(bbox, k=k, v=v))

    selectors = [s for s in selectors if s]
    if not selectors:
        return ""

    selector_block = "\n  ".join(selectors)
    return f"""
[out:json][timeout:{int(overpass_timeout)}];
(
  {selector_block}
);
out center tags;
""".strip()


def _extract_element_center(el: Dict[str, Any]) -> Optional[Tuple[float, float]]:
    if not isinstance(el, dict):
        return None
    if "lat" in el and "lon" in el:
        try:
            return float(el["lat"]), float(el["lon"])
        except Exception:
            return None
    c = el.get("center")
    if isinstance(c, dict) and "lat" in c and "lon" in c:
        try:
            return float(c["lat"]), float(c["lon"])
        except Exception:
            return None
    return None


def fetch_services_overpass(
    *,
    bbox: List[float],
    category_defs: List[Dict[str, Any]],
    max_results_per_category: int,
    deadline_ts: float,
    overpass_timeout: int,
    request_timeout: int,
) -> List[Dict[str, Any]]:
    try:
        import requests
    except Exception as e:
        raise RuntimeError(f"requests is required for Overpass fetch. Install it. Error: {e}")

    out: List[Dict[str, Any]] = []

    for cdef in category_defs:
        if _should_stop(deadline_ts):
            Actor.log.warning("Stopping fetch early due to runtime budget.")
            break

        cid = str(cdef.get("id") or "").strip()
        label = str(cdef.get("label") or cid).strip()
        group_id = str(cdef.get("group") or "").strip()
        group_label = str(cdef.get("group_label") or "").strip()

        tags_any = cdef.get("tagsAny") or DEFAULT_CATEGORY_TAGS_ANY.get(cid) or []
        Actor.log.info(
            f"[debug] preparing category={cid} group={group_id} tagsAny={json.dumps(tags_any, ensure_ascii=False)}"
        )

        if not cid or not tags_any:
            Actor.log.warning(f"Skipping category={cid} because tagsAny is empty.")
            continue

        q = _build_overpass_query_multi(bbox, tags_any=tags_any, overpass_timeout=overpass_timeout)
        if not q:
            Actor.log.warning(f"Empty Overpass query for category={cid}")
            continue

        last_err = None
        data = None

        for endpoint in OVERPASS_ENDPOINTS:
            if _should_stop(deadline_ts):
                break
            try:
                resp = requests.post(endpoint, data=q.encode("utf-8"), timeout=float(request_timeout))
                resp.raise_for_status()
                data = resp.json()
                last_err = None
                break
            except Exception as e:
                last_err = e
                continue

        if data is None:
            Actor.log.warning(
                f"Overpass failed for category={cid} on all endpoints. Continuing. Last error: {last_err}"
            )
            continue

        elements = data.get("elements") or []
        seen_ids = set()
        cat_items: List[Dict[str, Any]] = []

        for el in elements:
            if _should_stop(deadline_ts):
                break
            if not isinstance(el, dict):
                continue

            osm_type = el.get("type")
            osm_id = el.get("id")
            if osm_id is None:
                continue

            key = f"{osm_type}:{osm_id}"
            if key in seen_ids:
                continue

            center = _extract_element_center(el)
            if not center:
                continue

            tags = el.get("tags") or {}

            cat_items.append(
                {
                    "category": cid,
                    "category_name": label,
                    "category_group": group_id,
                    "category_group_name": group_label,
                    "osm_type": osm_type,
                    "osm_id": osm_id,
                    "lat": center[0],
                    "lon": center[1],
                    "tags": tags,
                }
            )
            seen_ids.add(key)

            if len(cat_items) >= int(max_results_per_category):
                break

        out.extend(cat_items)
        Actor.log.info(f"Fetched category={cid} items={len(cat_items)} (cap={max_results_per_category})")

    return out


# =========================
# OUTPUT HEADERS
# =========================
METRICS_HEADERS = [
    "study_name",
    "anchor_id",
    "anchor_name",
    "anchor_type",
    "anchor_lat",
    "anchor_lon",
    "radius_m",
    "radius_km",
    "category_group",
    "category_group_name",
    "category_id",
    "category_name",
    "services_count",
    "nearest_distance_m",
    "nearest_distance_km",
    "service_density_per_sqkm",
    "coverage_status",
    "accessibility_score",
    "coverage_adequate",
]

ENTITIES_HEADERS = [
    "study_name",
    "anchor_id",
    "anchor_name",
    "anchor_type",
    "anchor_lat",
    "anchor_lon",
    "radius_m",
    "radius_bucket",
    "category_group",
    "category_group_name",
    "category_group_label",
    "category_id",
    "category_name",
    "poi_type",
    "entity_id",
    "entity_name",
    "entity_name_is_fallback",
    "distance_m",
    "distance_km",
    "business_type",
    "phone",
    "email",
    "website",
    "brand",
    "operator",
    "tags_json",
    "poi_lat",
    "poi_lon",
    "source",
]

SUMMARY_FILE_HEADERS = [
    "study_name",
    "generated_at",
    "rows_pushed",
    "anchors_count",
    "radii_count",
    "categories_count",
    "groups_count",
    "services_total",
    "strict_mode",
    "entities_count",
    "pois_dataset_id",
    "pois_dataset_name",
    "coverage_status_counts_json",
    "notes_json",
]

SUMMARY_ANALYTICS_HEADERS = [
    "radius_m",
    "category_group_name",
    "category_name",
    "services_count",
    "nearest_distance_m",
    "density_per_sqkm",
    "coverage_status",
    "accessibility_score",
]

# =========================
# SUMMARY OUTPUT
# =========================
def build_summary_json(metrics_rows: List[Dict[str, Any]], study_name: str, *, strict_mode: bool) -> Dict[str, Any]:
    status_counts = dict(Counter((r.get("coverage_status") or "unknown") for r in metrics_rows))
    return {
        "study_name": study_name,
        "generated_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        "rows_pushed": len(metrics_rows),
        "anchors_count": len({x.get("anchor_id") for x in metrics_rows if x.get("anchor_id")}),
        "radii_count": len({x.get("radius_m") for x in metrics_rows if x.get("radius_m") is not None}),
        "categories_count": len({x.get("category_id") for x in metrics_rows if x.get("category_id")}),
        "groups_count": len({x.get("category_group") for x in metrics_rows if x.get("category_group")}),
        "services_total": sum(int(x.get("services_count") or 0) for x in metrics_rows),
        "coverage_status_counts": status_counts,
        "strict_mode": bool(strict_mode),
        "notes": [
            "Independent Overpass-based catchment analysis",
            "Group-based taxonomy supported (category_group/category_id)",
            "Use outputMode=raw to export POIs dataset (pois) for Streamlit mapping",
        ],
    }


def summary_json_to_record(summary_obj: Dict[str, Any]) -> Dict[str, Any]:
    return {
        "study_name": summary_obj.get("study_name"),
        "generated_at": summary_obj.get("generated_at"),
        "rows_pushed": summary_obj.get("rows_pushed"),
        "anchors_count": summary_obj.get("anchors_count"),
        "radii_count": summary_obj.get("radii_count"),
        "categories_count": summary_obj.get("categories_count"),
        "groups_count": summary_obj.get("groups_count"),
        "services_total": summary_obj.get("services_total"),
        "strict_mode": summary_obj.get("strict_mode"),
        "entities_count": summary_obj.get("entities_count"),
        "pois_dataset_id": summary_obj.get("pois_dataset_id"),
        "pois_dataset_name": summary_obj.get("pois_dataset_name"),
        "coverage_status_counts_json": json.dumps(summary_obj.get("coverage_status_counts", {}), ensure_ascii=False),
        "notes_json": json.dumps(summary_obj.get("notes", []), ensure_ascii=False),
    }


# =========================
# MAIN
# =========================
async def main() -> None:
    async with Actor:
        import sys

        Actor.log.info("### CATEGORY RESOLVER V2 ACTIVE ###")
        Actor.log.info(f"[debug] running file={__file__}")
        Actor.log.info("🚀 MAIN STARTED")
        Actor.log.info(f"[debug] python={sys.executable}")
        Actor.log.info(f"[debug] cwd={Path.cwd()}")
        Actor.log.info(f"[debug] PROJECT_ROOT={PROJECT_ROOT}")
        Actor.log.info(f"[debug] catalog_path={CATALOG_PATH} exists={CATALOG_PATH.exists()}")

        if not CATALOG_PATH.exists():
            raise RuntimeError(
                f"Missing required config file: {CATALOG_PATH}. "
                "Ensure config/category_catalog.json is included in the Actor build."
            )

        pois_ds = None
        pois_dataset_id = None

        project_input = PROJECT_ROOT / "input.json"

        Actor.log.info(f"[debug] project input path={project_input}")
        Actor.log.info(f"[debug] project input exists={project_input.exists()}")
        Actor.log.info(f"[debug] local apify input path={LOCAL_APIFY_INPUT_PATH}")
        Actor.log.info(f"[debug] local apify input exists={LOCAL_APIFY_INPUT_PATH.exists()}")

        input_data: Dict[str, Any]
        input_source = ""

        # 1) Local dev file
        if project_input.exists():
            input_data = _read_json_file(project_input, "project input.json")
            input_source = "project input.json"

        # 2) Local Apify storage file
        elif LOCAL_APIFY_INPUT_PATH.exists():
            input_data = _read_json_file(LOCAL_APIFY_INPUT_PATH, "local apify INPUT.json")
            input_source = "local apify INPUT.json"

        # 3) Actor input (cloud / task / API / UI)
        else:
            actor_input = await Actor.get_input()

            # Local run safeguard:
            # if both local files are missing, do not silently continue with stale local Actor input
            if Path.cwd() == PROJECT_ROOT:
                raise RuntimeError(
                    "Both local input sources are missing: "
                    "project-root input.json and apify_storage/key_value_stores/default/INPUT.json. "
                    "Create one of them for local runs."
                )

            if not actor_input:
                raise RuntimeError(
                    "No Actor input provided. Supply input in the Apify run/task/API/UI."
                )
            if not isinstance(actor_input, dict):
                raise RuntimeError("Actor input must be a JSON object.")

            input_data = actor_input
            input_source = "Actor.get_input()"
        Actor.log.info(f"[input] source = {input_source}")
        Actor.log.info(f"[input] Using {input_source}")
        Actor.log.info(f"[debug] FINAL input_data = {json.dumps(input_data, ensure_ascii=False)}")
        Actor.log.info(
            f"[input] summary: "
            f"study={input_data.get('studyName')}, "
            f"outputMode={input_data.get('outputMode')}, "
            f"outputFormats={input_data.get('outputFormats')}, "
            f"groups={input_data.get('serviceCategoryGroups')}"
        )

        # =========================
        # INPUT VALIDATION GUARD
        # =========================
        if not isinstance(input_data, dict):
            raise RuntimeError("Input must be a JSON object.")

        study_name_raw = input_data.get("studyName") or input_data.get("study_name") or "Catchment study"
        if not str(study_name_raw).strip():
            raise RuntimeError("studyName must not be empty.")

        output_mode_raw = str(input_data.get("outputMode") or "summary").strip().lower()
        if output_mode_raw not in ("summary", "raw"):
            raise RuntimeError("outputMode must be either 'summary' or 'raw'.")

        anchors_preview = _maybe_json(input_data.get("anchors"), [])
        if not isinstance(anchors_preview, list) or not anchors_preview:
            raise RuntimeError("anchors must contain at least one anchor.")

        valid_anchor_count = 0
        for i, a in enumerate(anchors_preview, start=1):
            if not isinstance(a, dict):
                continue
            lat = a.get("lat")
            lon = a.get("lon", a.get("lng"))
            try:
                lat = float(lat)
                lon = float(lon)
            except Exception:
                continue

            if not (-90 <= lat <= 90 and -180 <= lon <= 180):
                raise RuntimeError(f"Anchor #{i} has invalid coordinates: lat={lat}, lon={lon}")
            valid_anchor_count += 1

        if valid_anchor_count == 0:
            raise RuntimeError("No valid anchors found. Each anchor must include numeric lat/lon.")

        radii_preview = _maybe_json(
            input_data.get("radiiMeters")
            or input_data.get("radiusMeters")
            or input_data.get("radii"),
            [500, 1000, 2000],
        )
        radii_norm = _normalize_radii(radii_preview)
        if not radii_norm:
            raise RuntimeError("At least one positive radius is required in radiiMeters.")

        formats_preview = _maybe_json(
            input_data.get("outputFormats"),
            ["dataset", "csv", "xlsx", "summaryJson"],
        )
        formats_norm = _normalize_categories(formats_preview)
        allowed_formats = {"dataset", "csv", "xlsx", "summaryJson"}
        bad_formats = [f for f in formats_norm if f not in allowed_formats]
        if bad_formats:
            raise RuntimeError(
                f"Unsupported outputFormats: {bad_formats}. Allowed: {sorted(allowed_formats)}"
            )

        groups_preview = _maybe_json(
            input_data.get("serviceCategoryGroups") or input_data.get("categoryGroups"),
            [],
        )
        cats_preview = _maybe_json(
            input_data.get("serviceCategories") or input_data.get("categories"),
            [],
        )

        groups_norm = [str(x).strip().lower() for x in _normalize_categories(groups_preview) if str(x).strip()]
        cats_norm = [str(x).strip() for x in _normalize_categories(cats_preview) if str(x).strip()]

        if not groups_norm and not cats_norm:
            Actor.log.warning(
                "[input] No category filters supplied. Actor will fall back to all catalog categories."
            )

        study_name = str(study_name_raw).strip()

        time_limit_sec = _to_int(input_data.get("timeLimitSeconds"), 240)
        deadline_ts = _deadline(time_limit_sec)

        strict_mode = _coerce_bool(input_data.get("strictMode"), True)
        output_mode = output_mode_raw

        max_results = min(_to_int(input_data.get("maxResultsPerCategory"), 200), 1000)
        overpass_timeout = min(max(10, _to_int(input_data.get("overpassTimeoutSeconds"), 25)), 120)
        request_timeout = min(max(8, _to_int(input_data.get("requestTimeoutSeconds"), 18)), 120)

        anchors_raw = input_data.get("anchors")

        radii_raw = input_data.get("radiiMeters")
        if radii_raw is None:
            radii_raw = input_data.get("radiusMeters")
        if radii_raw is None:
            radii_raw = input_data.get("radii")

        groups_raw = input_data.get("serviceCategoryGroups")
        if groups_raw is None:
            groups_raw = input_data.get("categoryGroups")

        cats_raw = input_data.get("serviceCategories")
        if cats_raw is None:
            cats_raw = input_data.get("categories")

        formats_raw = input_data.get("outputFormats")

        anchors_any = _maybe_json(anchors_raw, [])
        radii_any = _maybe_json(radii_raw, [500, 1000, 2000])
        groups_any = _maybe_json(groups_raw, [])
        cats_any = _maybe_json(cats_raw, [])
        formats_any = _maybe_json(formats_raw, ["dataset", "csv", "xlsx", "summaryJson"])

        Actor.log.info(f"[debug] anchors_raw={anchors_raw}")
        Actor.log.info(f"[debug] radii_raw={radii_raw}")
        Actor.log.info(f"[debug] groups_raw={groups_raw}")
        Actor.log.info(f"[debug] cats_raw={cats_raw}")
        Actor.log.info(f"[debug] formats_raw={formats_raw}")
        Actor.log.info(f"[debug] anchors_any={anchors_any}")
        Actor.log.info(f"[debug] radii_any={radii_any}")
        Actor.log.info(f"[debug] groups_any={groups_any}")
        Actor.log.info(f"[debug] cats_any={cats_any}")
        Actor.log.info(f"[debug] formats_any={formats_any}")

        output_formats = _normalize_categories(formats_any)

        raw_anchors = anchors_any if isinstance(anchors_any, list) else [anchors_any]
        anchors: List[Dict[str, Any]] = []
        for i, a in enumerate(raw_anchors, start=1):
            if not isinstance(a, dict):
                continue

            a = dict(a)

            if "lon" not in a and "lng" in a:
                a["lon"] = a["lng"]
            if "lng" not in a and "lon" in a:
                a["lng"] = a["lon"]

            lat = a.get("lat")
            lon = a.get("lon")
            if lat is None or lon is None:
                continue

            anchors.append(
                {
                    "anchor_id": a.get("anchor_id") or a.get("id") or f"A{i}",
                    "anchor_name": a.get("anchor_name") or a.get("name") or a.get("label") or f"Anchor {i}",
                    "anchor_type": a.get("anchor_type") or a.get("type") or "origin",
                    "lat": float(lat),
                    "lon": float(lon),
                }
            )

        if not anchors:
            await Actor.set_value(
                "catchment_metrics.csv",
                records_to_csv_text([], headers=METRICS_HEADERS),
                content_type="text/csv; charset=utf-8",
            )
            await Actor.set_value(
                "entities_within_radius.csv",
                records_to_csv_text([], headers=ENTITIES_HEADERS),
                content_type="text/csv; charset=utf-8",
            )
            await Actor.set_value(
                "catchment_summary.csv",
                records_to_csv_text([], headers=SUMMARY_FILE_HEADERS),
                content_type="text/csv; charset=utf-8",
            )
            await Actor.set_value(
                "catchment_metrics.xlsx",
                records_to_xlsx_bytes([], headers=METRICS_HEADERS),
                content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
            await Actor.set_value(
                "entities_within_radius.xlsx",
                records_to_xlsx_bytes([], headers=ENTITIES_HEADERS),
                content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
            await Actor.set_value(
                "catchment_summary.xlsx",
                records_to_xlsx_bytes([], headers=SUMMARY_ANALYTICS_HEADERS),
                content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            )
            await Actor.set_value(
                "OUTPUT",
                {"error": "No valid anchors"},
                content_type="application/json; charset=utf-8",
            )
            return

        radii = _normalize_radii(radii_any) or [500, 1000, 2000]
        selected_groups = [str(x).strip().lower() for x in _normalize_categories(groups_any) if str(x).strip()]
        selected_categories = [str(x).strip() for x in _normalize_categories(cats_any) if str(x).strip()]

        Actor.log.info(f"[debug] normalized selected_groups={selected_groups}")
        Actor.log.info(f"[debug] normalized selected_categories={selected_categories}")

        catalog = load_category_catalog()
        gmap = catalog_groups_by_id(catalog)
        cmap = catalog_categories_by_id(catalog)

        available_groups = sorted(
            {
                str(v.get("group") or "").strip().lower()
                for v in cmap.values()
                if str(v.get("group") or "").strip()
            }
        )
        Actor.log.info(f"[debug] available catalog groups={available_groups}")

        unknown_groups = [g for g in selected_groups if g not in available_groups]
        if unknown_groups:
            raise ValueError(
                f"Unknown serviceCategoryGroups: {unknown_groups}. "
                f"Available groups: {available_groups}"
            )

        categories = expand_groups_to_categories(
            selected_groups=selected_groups,
            selected_categories=selected_categories,
            categories_map=cmap,
        )

        Actor.log.info(f"[debug] categories resolved from filters={categories}")

        if not categories:
            if selected_groups or selected_categories:
                raise ValueError(
                    "Category filters were provided, but no valid categories were resolved. "
                    f"selected_groups={selected_groups}, selected_categories={selected_categories}, "
                    f"available_groups={available_groups}"
                )
            categories = list(cmap.keys())
            Actor.log.warning("[debug] No category filters provided. Falling back to ALL catalog categories.")

        validate_requested_categories(
            selected_groups=selected_groups,
            selected_categories=selected_categories,
            resolved_categories=categories,
            categories_map=cmap,
        )

        if selected_groups:
            categories = [
                cid for cid in categories
                if str((cmap.get(cid) or {}).get("group") or "").strip().lower() in selected_groups
            ]
            Actor.log.info(f"[debug] categories after final group enforcement={categories}")

        if selected_categories:
            direct_set = set(selected_categories)
            categories = [
                cid for cid in categories
                if cid in direct_set
                or str((cmap.get(cid) or {}).get("group") or "").strip().lower() in selected_groups
            ]
            Actor.log.info(f"[debug] categories after direct-category enforcement={categories}")

        if not categories:
            raise ValueError(
                "After final enforcement, no categories remained. "
                f"selected_groups={selected_groups}, selected_categories={selected_categories}"
            )

        Actor.log.info(f"[debug] final fetch categories={categories}")
        Actor.log.info(f"[debug] categories just before category_defs={categories}")

        category_defs: List[Dict[str, Any]] = []
        for cid in categories:
            c = dict(cmap.get(cid) or {"id": cid, "label": cid})
            c.setdefault("id", cid)
            c.setdefault("label", c.get("label") or cid)

            gid = str(c.get("group") or "").strip()
            glabel = str(gmap.get(gid, {}).get("label") or "").strip()
            c["group"] = gid
            c["group_label"] = glabel

            tags_any = c.get("tagsAny") or DEFAULT_CATEGORY_TAGS_ANY.get(cid) or []
            c["tagsAny"] = tags_any

            if not c["tagsAny"]:
                Actor.log.warning(f"Category '{cid}' has no tagsAny mapping; it will return 0 results.")
            category_defs.append(c)

        max_radius_m = max(radii) if radii else 2000
        bbox = bbox_from_anchors(anchors, max_radius_m=max_radius_m, extra_pad_m=200)
        Actor.log.info(
            f"[overpass] bbox s,w,n,e={bbox} radii={radii} "
            f"categories={categories} count={len(categories)} cap={max_results}"
        )

        if output_mode == "raw":
            pois_ds = await Actor.open_dataset(name="pois")
            Actor.log.info("[debug] opened dataset: pois")
            for attr in ("id", "_id"):
                try:
                    v = getattr(pois_ds, attr, None)
                    if isinstance(v, str) and v.strip():
                        pois_dataset_id = v.strip()
                        break
                except Exception:
                    pass

        Actor.log.info(f"[debug] categories just before fetch={categories}")

        all_services = fetch_services_overpass(
            bbox=bbox,
            category_defs=category_defs,
            max_results_per_category=max_results,
            deadline_ts=deadline_ts,
            overpass_timeout=overpass_timeout,
            request_timeout=request_timeout,
        )
        Actor.log.info(f"Fetched total services={len(all_services)}")

        if strict_mode:
            tagsany_by_cat = {c["id"]: (c.get("tagsAny") or []) for c in category_defs}
            strict_filtered: List[Dict[str, Any]] = []
            for s in all_services:
                cid = s.get("category")
                if cid not in tagsany_by_cat:
                    continue
                if tag_matches_any(s.get("tags") or {}, tagsany_by_cat[cid]):
                    strict_filtered.append(s)
            all_services = strict_filtered
            Actor.log.info(f"After strict filtering services={len(all_services)}")

        services_by_cat: Dict[str, List[Dict[str, Any]]] = {cid: [] for cid in categories}
        for s in all_services:
            cid = s.get("category")
            if cid in services_by_cat:
                services_by_cat[cid].append(s)

        nearest_by_anchor_cat: Dict[Tuple[str, str], Optional[int]] = {}
        for a in anchors:
            aid = str(a["anchor_id"])
            lat0 = float(a["lat"])
            lon0 = float(a["lon"])
            for cid in categories:
                best: Optional[float] = None
                for s in services_by_cat.get(cid, []):
                    lat = _to_float(s.get("lat"), 0.0)
                    lon = _to_float(s.get("lon"), 0.0)
                    if lat == 0.0 and lon == 0.0:
                        continue
                    d = haversine_m(lat0, lon0, lat, lon)
                    if best is None or d < best:
                        best = d
                nearest_by_anchor_cat[(aid, cid)] = int(best) if best is not None else None

        cat_label_map = {c["id"]: str(c.get("label") or c["id"]) for c in category_defs}
        cat_group_map = {c["id"]: str(c.get("group") or "") for c in category_defs}
        cat_group_label_map = {c["id"]: str(c.get("group_label") or "") for c in category_defs}

        metrics_rows: List[Dict[str, Any]] = []
        entity_rows: List[Dict[str, Any]] = []

        analysis_deadline_ts = time.time() + max(10.0, _time_left(deadline_ts))

        for a in anchors:
            lat0 = float(a["lat"])
            lon0 = float(a["lon"])
            aid = str(a["anchor_id"])
            aname = str(a.get("anchor_name") or "")
            atype = str(a.get("anchor_type") or "")

            for r in radii:
                if _should_stop(analysis_deadline_ts, safety=0.2):
                    Actor.log.warning("Stopping early due to runtime budget (analysis loop).")
                    break

                for cid in categories:
                    cname = cat_label_map.get(cid, cid)
                    gid = cat_group_map.get(cid, "")
                    glabel = cat_group_label_map.get(cid, "")

                    inside: List[Dict[str, Any]] = []
                    for s in services_by_cat.get(cid, []):
                        lat = _to_float(s.get("lat"), 0.0)
                        lon = _to_float(s.get("lon"), 0.0)
                        if lat == 0.0 and lon == 0.0:
                            continue
                        d = haversine_m(lat0, lon0, lat, lon)
                        if d <= float(r):
                            inside.append(s)

                    services_count = len(inside)
                    nearest_m = nearest_by_anchor_cat.get((aid, cid))

                    metrics_rows.append(
                        {
                            "study_name": study_name,
                            "anchor_id": aid,
                            "anchor_name": aname,
                            "anchor_type": atype,
                            "anchor_lat": lat0,
                            "anchor_lon": lon0,
                            "radius_m": int(r),
                            "category_group": gid,
                            "category_group_name": glabel,
                            "category_id": cid,
                            "category_name": cname,
                            "services_count": services_count,
                            "nearest_distance_m": nearest_m,
                            "coverage_status": "adequate" if services_count > 0 else "insufficient",
                            "coverage_adequate": services_count > 0,
                        }
                    )

                    if output_mode == "raw" and pois_ds is not None and inside:
                        poi_rows: List[Dict[str, Any]] = []
                        seen: set[str] = set()

                        for s in inside:
                            osm_type = s.get("osm_type")
                            osm_id = s.get("osm_id")
                            key = f"{aid}:{int(r)}:{cid}:{osm_type}:{osm_id}"
                            if key in seen:
                                continue
                            seen.add(key)

                            plat = _to_float(s.get("lat"), 0.0)
                            plon = _to_float(s.get("lon"), 0.0)
                            if plat == 0.0 and plon == 0.0:
                                continue

                            distance_m = int(haversine_m(lat0, lon0, plat, plon))
                            tags = s.get("tags") or {}

                            entity_name = ""
                            entity_name_is_fallback = False
                            for k in ("name", "brand", "operator"):
                                v = tags.get(k)
                                if isinstance(v, str) and v.strip():
                                    entity_name = v.strip()
                                    break
                            if not entity_name:
                                entity_name = f"{cname}-{osm_id}"
                                entity_name_is_fallback = True

                            row = {
                                "study_name": study_name,
                                "anchor_id": aid,
                                "anchor_name": aname,
                                "anchor_type": atype,
                                "anchor_lat": lat0,
                                "anchor_lon": lon0,
                                "radius_m": int(r),
                                "category_group": gid,
                                "category_group_name": glabel,
                                "category_id": cid,
                                "category_name": cname,
                                "entity_id": f"{osm_type}:{osm_id}",
                                "entity_name": entity_name,
                                "entity_name_is_fallback": entity_name_is_fallback,
                                "distance_m": distance_m,
                                "business_type": cid,
                                "phone": tags.get("phone") or tags.get("contact:phone"),
                                "email": tags.get("email") or tags.get("contact:email"),
                                "website": tags.get("website") or tags.get("contact:website"),
                                "brand": tags.get("brand"),
                                "operator": tags.get("operator"),
                                "tags_json": json.dumps(tags, ensure_ascii=False),
                                "poi_lat": float(plat),
                                "poi_lon": float(plon),
                                "source": "osm",
                            }

                            row = enrich_poi_record(row)
                            poi_rows.append(row)
                            entity_rows.append({k: row.get(k) for k in ENTITIES_HEADERS})

                        if poi_rows:
                            await pois_ds.push_data(poi_rows)

        metrics_rows = enrich_summary_rows(metrics_rows)
        summary_analytics_rows = build_summary_analytics_rows(metrics_rows)

        Actor.log.info(f"[export] output_mode={output_mode}")
        Actor.log.info(f"[export] output_formats={output_formats}")
        Actor.log.info(f"[export] metrics_rows={len(metrics_rows)} entity_rows={len(entity_rows)} summary_rows={len(summary_analytics_rows)}")

        if "dataset" in output_formats:
            def _chunks(lst: List[Dict[str, Any]], n: int = 500) -> Iterable[List[Dict[str, Any]]]:
                for i in range(0, len(lst), n):
                    yield lst[i : i + n]

            for batch in _chunks(metrics_rows, 500):
                await Actor.push_data(batch)

        summary_obj = build_summary_json(metrics_rows, study_name, strict_mode=strict_mode)
        summary_obj["entities_count"] = len(entity_rows) if output_mode == "raw" else 0

        if pois_dataset_id:
            summary_obj["pois_dataset_id"] = pois_dataset_id
        else:
            summary_obj["pois_dataset_name"] = "pois"

        await Actor.set_value("OUTPUT", summary_obj, content_type="application/json; charset=utf-8")

        if "summaryJson" in output_formats:
            await Actor.set_value(
                "summary.json",
                json.dumps(summary_obj, ensure_ascii=False, indent=2),
                content_type="application/json; charset=utf-8",
            )
            await Actor.set_value(
                "catchment_summary.json",
                json.dumps(summary_obj, ensure_ascii=False, indent=2),
                content_type="application/json; charset=utf-8",
            )

        if "csv" in output_formats:
            await Actor.set_value(
                "catchment_metrics.csv",
                records_to_csv_text(metrics_rows, headers=METRICS_HEADERS),
                content_type="text/csv; charset=utf-8",
            )
            await Actor.set_value(
                "entities_within_radius.csv",
                records_to_csv_text(entity_rows if output_mode == "raw" else [], headers=ENTITIES_HEADERS),
                content_type="text/csv; charset=utf-8",
            )
            await Actor.set_value(
                "catchment_summary.csv",
                records_to_csv_text(summary_analytics_rows, headers=SUMMARY_ANALYTICS_HEADERS),
                content_type="text/csv; charset=utf-8",
            )

        if "xlsx" in output_formats:
            Actor.log.info("[xlsx] XLSX export requested")
            mx = records_to_xlsx_bytes(metrics_rows, headers=METRICS_HEADERS)
            ex = records_to_xlsx_bytes(entity_rows if output_mode == "raw" else [], headers=ENTITIES_HEADERS)
            sx = records_to_xlsx_bytes(summary_analytics_rows, headers=SUMMARY_ANALYTICS_HEADERS)

            Actor.log.info(
                f"[xlsx] sizes: metrics={0 if mx is None else len(mx)}, "
                f"entities={0 if ex is None else len(ex)}, "
                f"summary={0 if sx is None else len(sx)}"
            )

            if mx:
                await Actor.set_value(
                    "catchment_metrics.xlsx",
                    mx,
                    content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
                Actor.log.info("[xlsx] saved catchment_metrics.xlsx")

            if ex:
                await Actor.set_value(
                    "entities_within_radius.xlsx",
                    ex,
                    content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
                Actor.log.info("[xlsx] saved entities_within_radius.xlsx")

            if sx:
                await Actor.set_value(
                    "catchment_summary.xlsx",
                    sx,
                    content_type="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                )
                Actor.log.info("[xlsx] saved catchment_summary.xlsx")

        Actor.log.info("DONE (GeoLead Catchment Suite).")


if __name__ == "__main__":
    import asyncio
    asyncio.run(main())