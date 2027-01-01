# ============================================================
# Nominatim geocoding + Overpass POIs (OpenStreetMap)
# ============================================================
import time
import os
import re
import requests
import streamlit as st
from typing import Any, Dict, Optional, List, Tuple
from datetime import datetime, timedelta, timezone
from itertools import zip_longest
from config import (NOMINATIM_URL, OVERPASS_URL, NOTABLE_KEYS, INTEREST_TO_TAGS, DEFAULT_TAGS, FAST_CHANGING)


@st.cache_data(ttl=24 * 3600)
def geocode_city(city: str, user_agent: str) -> Optional[Dict[str, Any]]:
    headers = {"User-Agent": (user_agent or f"trip-planner-capstone/1.0 ({os.getenv('CONTACT_EMAIL')}")}
    params = {"q": city, "format": "json", "limit": 1, "accept-language": "en"}
    time.sleep(1.0)  # be polite
    r = requests.get(NOMINATIM_URL, params=params, headers=headers, timeout=20)
    r.raise_for_status()
    data = r.json()
    if not data:
        return None
    top = data[0]
    return {"lat": float(top["lat"]), "lon": float(top["lon"]), "display_name": top.get("display_name", city), "place_type": top.get("addresstype", "")}


def _merge_tag_filters(pairs: List[Tuple[str, str]]) -> List[Tuple[str, str]]:
    return list(dict.fromkeys(pairs))


def _overpass_query(lat: float, lon: float, radius_m: int, tag_filters: List[Tuple[str, str]]) -> str:
    parts = []
    cutoff = (datetime.now(timezone.utc) - timedelta(days=730)).strftime("%Y-%m-%dT00:00:00Z")
    for k, v in tag_filters:
        newer = f'(newer:"{cutoff}")' if k == "shop" or FAST_CHANGING & set(v.split("|")) else ""
        notable = '["wikidata"]' if k in NOTABLE_KEYS or v == "place_of_worship" else ""
        for element in ("node", "way", "relation"):
            parts.append(f'{element}(around:{radius_m},{lat},{lon})["{k}"~"^({v})$"]["name"]{notable}{newer};')
    body = "\n".join(parts)
    return f"""
[out:json][timeout:35];
(
{body}
);
out center meta;
"""


def _category_from_tags(tags: Dict[str, str]) -> str:
    for key in ["tourism", "amenity", "leisure", "historic", "natural", "shop"]:
        if key in tags:
            return f"{key}:{tags.get(key)}"
    if any(key in tags for key in NOTABLE_KEYS):
        return "architecture"
    return "other"


def _balanced_order(pois: List[Dict[str, Any]], interests: Tuple[str, ...]) -> List[Dict[str, Any]]:
    groups = [[p for p in pois if intr in p["interests"]] for intr in interests]
    picked = {}
    for turn in zip_longest(*groups):
        for p in turn:
            if p is not None:
                picked.setdefault(p["poi_id"], p)
    for p in pois:
        picked.setdefault(p["poi_id"], p)
    return list(picked.values())


@st.cache_data(ttl=6 * 3600)
def fetch_pois(city: str, interests: Tuple[str, ...], radius_km: float, limit: int, user_agent: str) -> Dict[str, Any]:
    geo = geocode_city(city, user_agent=user_agent)
    if not geo:
        return {"city_key": city.strip().lower(), "display_name": city, "lat": None, "lon": None, "pois": [], "error": "No geocode result"}

    lat, lon = geo["lat"], geo["lon"]
    display_name = geo["display_name"]
    city_key = display_name.strip().lower()

    pairs: List[Tuple[str, str]] = []
    for intr in interests:
        pairs.extend(INTEREST_TO_TAGS.get(intr, []))
    if not pairs:
        pairs = DEFAULT_TAGS

    tag_filters = _merge_tag_filters(pairs)
    radius_m = int(max(500, radius_km * 1000))
    q = _overpass_query(lat, lon, radius_m, tag_filters)

    last_err = None
    for attempt in range(3):
        try:
            r = requests.post(OVERPASS_URL, data={"data": q}, headers={"User-Agent": user_agent}, timeout=60)
            if r.status_code == 429:
                last_err = "Overpass is busy (429)"
                time.sleep(1.5 * (2 ** attempt))
                continue
            r.raise_for_status()
            data = r.json()
            if data.get("remark"):
                raise RuntimeError(data["remark"])

            seen = set()
            out = []
            for el in data.get("elements", []):
                tags = el.get("tags") or {}
                name = tags.get("name")
                if not name:
                    continue

                if "lat" in el and "lon" in el:
                    plat, plon = el["lat"], el["lon"]
                else:
                    c = el.get("center") or {}
                    plat, plon = c.get("lat"), c.get("lon")
                if plat is None or plon is None:
                    continue

                poi_id = f"osm_{el['type']}_{el['id']}"
                if poi_id in seen:
                    continue
                seen.add(poi_id)

                out.append(
                    {
                        "poi_id": poi_id,
                        "name": name,
                        "category": _category_from_tags(tags),
                        "interests": [
                            intr for intr in interests
                            if any(re.fullmatch(v, tags.get(k, "")) for k, v in INTEREST_TO_TAGS.get(intr, []))
                        ],
                        "notable": ("wikidata" in tags) + ("wikipedia" in tags),
                        "last_updated": el.get("timestamp", "")[:10],
                        "lat": float(plat),
                        "lon": float(plon),
                        "url": tags.get("website") or tags.get("url") or "",
                    }
                )

            out.sort(key=lambda p: (p["notable"], p["last_updated"]), reverse=True)
            out = _balanced_order(out, interests)

            return {"city_key": city_key, "display_name": display_name, "lat": lat, "lon": lon, "pois": out[: max(1, min(limit, 200))], "error": ""}

        except Exception as e:
            last_err = e
            time.sleep(1.0 * (2 ** attempt))

    return {"city_key": city_key, "display_name": display_name, "lat": lat, "lon": lon, "pois": [], "error": str(last_err)}


# ============================================================
# Itinerary rendering (nice UI)
# ============================================================
def format_poi(pid: str, allowed: Dict[str, Any]) -> str:
    p = allowed.get(pid) or {}
    name = p.get("name") or pid
    cat = p.get("category") or ""
    label = cat.split(":")[-1].replace("_", " ")
    if not label or label in ("yes", "other"):
        return name
    return f"{name} ({label})"
