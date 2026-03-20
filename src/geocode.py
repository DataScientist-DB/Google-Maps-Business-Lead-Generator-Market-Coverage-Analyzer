from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Optional, Dict, Any

import requests


@dataclass
class GeocodeResult:
    lat: float
    lon: float
    provider: str = "nominatim"
    confidence: str = "address"
    raw: Dict[str, Any] | None = None


class NominatimGeocoder:
    """
    Minimal, safe Nominatim geocoder:
    - 1 req/sec throttling
    - in-memory cache
    - clear failure handling
    """
    def __init__(self, user_agent: str, min_interval_sec: float = 1.0, timeout_sec: int = 20):
        self.user_agent = user_agent or "apify-actor-7-geolead-suite"
        self.min_interval_sec = max(0.1, float(min_interval_sec))
        self.timeout_sec = int(timeout_sec)
        self._last_ts = 0.0
        self._cache: Dict[str, Optional[GeocodeResult]] = {}

    def geocode(self, query: str, country_codes: str | None = None) -> Optional[GeocodeResult]:
        q = (query or "").strip()
        if not q:
            return None

        cc = (country_codes or "").strip().lower() or None
        cache_key = f"{q}||{cc or ''}".lower()
        if cache_key in self._cache:
            return self._cache[cache_key]

        # throttle
        now = time.time()
        wait = self.min_interval_sec - (now - self._last_ts)
        if wait > 0:
            time.sleep(wait)

        url = "https://nominatim.openstreetmap.org/search"
        params = {"q": q, "format": "json", "limit": 1}
        if cc:
            params["countrycodes"] = cc

        headers = {"User-Agent": self.user_agent, "Accept": "application/json"}

        try:
            resp = requests.get(url, params=params, headers=headers, timeout=self.timeout_sec)
            self._last_ts = time.time()

            if resp.status_code != 200:
                self._cache[cache_key] = None
                return None

            data = resp.json() or []
            if not data:
                self._cache[cache_key] = None
                return None

            item = data[0]
            lat = float(item.get("lat"))
            lon = float(item.get("lon"))
            out = GeocodeResult(lat=lat, lon=lon, provider="nominatim", confidence="address", raw=item)
            self._cache[cache_key] = out
            return out

        except Exception:
            self._cache[cache_key] = None
            return None


def build_geocode_query(entity: Dict[str, Any]) -> str:
    """
    Build the best possible address string for geocoding.
    """
    address = (entity.get("address") or "").strip()
    location = (entity.get("location") or "").strip()
    name = (entity.get("entity_name") or "").strip()

    parts = []
    if address:
        parts.append(address)
    if location and location not in address:
        parts.append(location)

    if not parts and (name or location):
        parts = [p for p in [name, location] if p]

    return ", ".join([p for p in parts if p]).strip()
