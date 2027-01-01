# ============================================================
# JSON extraction + validation
# ============================================================
import json
from anthropic import Anthropic
from typing import Any, Dict, List, Tuple, Optional
from config import MAX_TOKENS


def extract_json(text: str) -> Dict[str, Any]:
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end == -1 or end <= start:
        raise ValueError("No JSON object found in model output.")
    return json.loads(text[start: end + 1])


def validate_itinerary_poi_ids(itin: Dict[str, Any], allowed_pois: Dict[str, Any]) -> List[str]:
    valid = set(allowed_pois.keys())
    bad = []
    for day in itin.get("days", []) or []:
        for block in ["morning", "afternoon", "evening"]:
            for item in day.get(block, []) or []:
                pid = item.get("poi_id")
                if pid and pid not in valid:
                    bad.append(pid)
    return sorted(set(bad))


def repair_itinerary(client: Anthropic, model: str, itin: Dict[str, Any], bad: List[str], allowed: Dict[str, Any]) -> Dict[str, Any]:
    valid_places = [
        {"poi_id": pid, "name": p.get("name"), "category": p.get("category")}
        for pid, p in allowed.items()
    ]
    prompt = f"""This itinerary uses poi_ids that do not exist: {bad}
    Replace only those stops with suitable places from VALID PLACES, using the exact poi_id.
    Keep everything else the same. Return only the full corrected JSON.

    ITINERARY:
    {json.dumps(itin, ensure_ascii=False)}

    VALID PLACES:
    {json.dumps(valid_places, ensure_ascii=False)}"""

    resp = client.messages.create(model=model, max_tokens=MAX_TOKENS, messages=[{"role": "user", "content": prompt}])
    if resp.stop_reason == "max_tokens":
        raise RuntimeError("Response was cut off; increase max_tokens.")

    text = "".join(b.text for b in resp.content if b.type == "text")
    return extract_json(text)


def other_days_unchanged(old_itin: Dict[str, Any], new_itin: Dict[str, Any], target_day: int) -> Tuple[bool, List[int]]:
    old_days = {int(d.get("day")): d for d in (old_itin.get("days") or []) if d.get("day") is not None}
    new_days = {int(d.get("day")): d for d in (new_itin.get("days") or []) if d.get("day") is not None}

    changed = []
    for day_num, old_d in old_days.items():
        if day_num == target_day:
            continue
        new_d = new_days.get(day_num)
        if new_d is None:
            changed.append(day_num)
            continue
        if json.dumps(old_d, sort_keys=True) != json.dumps(new_d, sort_keys=True):
            changed.append(day_num)

    return (len(changed) == 0), sorted(changed)


def attach_sources(itin: Dict[str, Any], chunks: Dict[str, Any], old_itin: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    known = {}
    for day in (old_itin or {}).get("days", []) or []:
        for s in day.get("sources") or []:
            known[s.get("chunk_id")] = s
    known.update(chunks)

    for day in itin.get("days", []) or []:
        real = []
        for s in day.get("sources") or []:
            chunk_id = s.get("chunk_id")
            if chunk_id in known:
                real.append(known[chunk_id])
        day["sources"] = real
    return itin
