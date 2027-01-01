# ============================================================
# Session state persistence (prevents losing itinerary on reruns/restarts)
# ============================================================
import json
import time
import streamlit as st
from config import DATA_DIR, APP_STATE_PATH, FEEDBACK_PATH, LOCAL_SAVE, EXAMPLE_PATH, MIN_VOTES
from typing import Any, Dict


def save_app_state() -> None:
    if not LOCAL_SAVE or not st.session_state.get("autosave_enabled", True):
        return
    state = {
        "itinerary": st.session_state.get("itinerary"),
        "allowed_pois": st.session_state.get("allowed_pois"),
        "center": st.session_state.get("center"),
        "matched_place": st.session_state.get("matched_place"),
        "trip_start": st.session_state.get("trip_start"),
        "city_key": st.session_state.get("city_key"),
    }
    # Only save if we actually have an itinerary
    if not state["itinerary"] or not state["allowed_pois"]:
        return
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    APP_STATE_PATH.write_text(json.dumps(state, ensure_ascii=False), encoding="utf-8")


def load_app_state() -> None:
    if not LOCAL_SAVE:
        return
    if st.session_state.get("_loaded_app_state"):
        return
    st.session_state["_loaded_app_state"] = True

    if "itinerary" in st.session_state and st.session_state.get("itinerary"):
        return

    if not APP_STATE_PATH.exists():
        return

    try:
        state = json.loads(APP_STATE_PATH.read_text(encoding="utf-8"))
        if isinstance(state, dict) and state.get("itinerary") and state.get("allowed_pois"):
            st.session_state["itinerary"] = state["itinerary"]
            st.session_state["allowed_pois"] = state["allowed_pois"]
            st.session_state["center"] = state.get("center", {}) or {}
            st.session_state["matched_place"] = state.get("matched_place", "") or ""
            st.session_state["trip_start"] = state.get("trip_start", "") or ""
            st.session_state["city_key"] = state.get("city_key", "") or ""
    except Exception:
        # If corrupt, ignore
        return


def load_example_trip() -> bool:
    try:
        state = json.loads(EXAMPLE_PATH.read_text(encoding="utf-8"))
        if isinstance(state, dict) and state.get("itinerary") and state.get("allowed_pois"):
            st.session_state["itinerary"] = state["itinerary"]
            st.session_state["allowed_pois"] = state["allowed_pois"]
            st.session_state["center"] = state.get("center", {}) or {}
            st.session_state["matched_place"] = state.get("matched_place", "") or ""
            st.session_state["trip_start"] = state.get("trip_start", "") or ""
            st.session_state["city_key"] = state.get("city_key", "") or ""
            return True
    except Exception as e:
        print("DEBUG example trip:", e)
        return False


def clear_app_state() -> None:
    st.session_state.pop("itinerary", None)
    st.session_state.pop("allowed_pois", None)
    st.session_state.pop("center", None)
    st.session_state.pop("matched_place", None)
    st.session_state.pop("trip_start", None)
    st.session_state.pop("city_key", None)
    if LOCAL_SAVE and APP_STATE_PATH.exists():
        try:
            APP_STATE_PATH.unlink()
        except Exception:
            pass


# ============================================================
# Feedback storage + boosts
# ============================================================
def append_feedback(event: Dict[str, Any]) -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    event = dict(event)
    event["ts"] = time.time()
    with FEEDBACK_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event, ensure_ascii=False) + "\n")


def feedback_boost_map(city_key: str) -> Dict[str, float]:
    """
    Simple boosting:
      +0.25 per upvote, -0.35 per downvote (per destination).
    """
    if not FEEDBACK_PATH.exists():
        return {}

    pos, neg = {}, {}
    for line in FEEDBACK_PATH.read_text(encoding="utf-8").splitlines():
        try:
            e = json.loads(line)
        except Exception:
            continue
        if (e.get("city_key") or "") != city_key:
            continue
        poi_id = e.get("poi_id")
        if not poi_id:
            continue
        if e.get("vote") == "up":
            pos[poi_id] = pos.get(poi_id, 0) + 1
        elif e.get("vote") == "down":
            neg[poi_id] = neg.get(poi_id, 0) + 1

    boost = {}
    for poi_id in set(pos) | set(neg):
        ups, downs = pos.get(poi_id, 0), neg.get(poi_id, 0)
        if ups + downs < MIN_VOTES:
            continue
        boost[poi_id] = 0.25 * ups - 0.35 * downs
    return boost