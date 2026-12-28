import unicodedata
import re
import os
import requests
import streamlit as st
from anthropic import Anthropic
from typing import Any, Dict, List
from difflib import SequenceMatcher
from itinerary import repair_itinerary, validate_itinerary_poi_ids

FILLER = {"the", "and", "restaurant", "cafe", "bar"}


def _name_words(name: str) -> List[str]:
    plain = unicodedata.normalize("NFKD", name).encode("ascii", "ignore").decode().lower()
    return re.findall(r"[a-z0-9]+", plain.replace("'", ""))


def _same_name(a: str, b: str) -> bool:
    wa, wb = _name_words(a), _name_words(b)
    if not wa or not wb:
        return a.strip().lower() == b.strip().lower()
    if set(wa) <= set(wb) or set(wb) <= set(wa):
        return True
    ka, kb = set(wa) - FILLER, set(wb) - FILLER
    if min(len(ka), len(kb)) >= 2 and len(ka & kb) / min(len(ka), len(kb)) >= 0.75:
        return True
    return SequenceMatcher(None, "".join(wa), "".join(wb)).ratio() >= 0.85


@st.cache_data(ttl=3600)
def verify_poi(name: str, lat: float, lon: float) -> str:
    """Return "open", "closed" or "unknown"."""
    api_key = os.getenv("GOOGLE_PLACES_API_KEY", "")
    if not api_key:
        return "unknown"
    try:
        r = requests.post(
            "https://places.googleapis.com/v1/places:searchText",
            headers={
                "X-Goog-Api-Key": api_key,
                "X-Goog-FieldMask": "places.displayName,places.location,places.businessStatus"
            },
            json={
                "textQuery": name,
                "locationBias": {"circle": {"center": {"latitude": lat, "longitude": lon}, "radius": 200.0}}
            },
            timeout=15
        )
        r.raise_for_status()
        places = r.json().get("places", [])
    except requests.RequestException as e:
        print("DEBUG verify_poi:", e)
        return "unknown"

    # Keep only places within about 300 m away
    places = [
        p for p in places
        if abs(p["location"]["latitude"] - lat) < 0.003 and abs(p["location"]["longitude"] - lon) < 0.005
    ]

    # Keep only places with the same name
    places = [p for p in places if _same_name(name, p["displayName"]["text"])]
    if not places:
        return "unknown"

    # Translate Google's status
    status = places[0].get("businessStatus", "")
    if status == "OPERATIONAL":
        return "open"
    if status in ("CLOSED_TEMPORARILY", "CLOSED_PERMANENTLY"):
        return "closed"
    return "unknown"


def check_itinerary(itin: Dict[str, Any], allowed: Dict[str, Any]) -> Dict[str, str]:
    """Return {poi_id: "open", "closed", or "unknown"} for every stop."""
    results = {}
    for day in itin.get("days", []) or []:
        for block in ["morning", "afternoon", "evening"]:
            for item in day.get(block, []) or []:
                pid = item.get("poi_id")
                if pid not in allowed or pid in results:
                    continue
                place = allowed[pid]
                results[pid] = verify_poi(place["name"], place["lat"], place["lon"])
    return results


def check_and_replace(client: Anthropic, model: str, itin: Dict[str, Any], allowed: Dict[str, Any]) -> Dict[str, Any]:
    status = check_itinerary(itin, allowed)
    closed = [pid for pid, s in status.items() if s == "closed"]
    if closed:
        still_ok = {pid: p for pid, p in allowed.items() if pid not in closed}
        try:
            fixed = repair_itinerary(client, model, itin, closed, still_ok)
            if not validate_itinerary_poi_ids(fixed, still_ok):
                itin = fixed
                status = check_itinerary(itin, allowed)
        except Exception as e:
            print("DEBUG replace failed:", e)
    for pid, s in status.items():
        allowed[pid]["status"] = s
    return itin
