"""
Trip Planner Capstone (Streamlit-only) with:
- Agent + tool calling (Claude Responses API)
- Live POIs via OpenStreetMap (Nominatim + Overpass)
- Optional Wikivoyage RAG (runtime fetch + TF-IDF retrieval)
- Feedback loop that boosts POI ranking per destination
- Faster defaults + visible step trace
- Nicer itinerary rendering + readable light map

- FIXES:
  1) Dots are smaller and scale nicely (meters + pixel clamps)
  2) Changing "Map: show day" no longer wipes the UI (itinerary render is outside the button)
  3) Itinerary persists: saved to disk (data/app_state.json) + reloaded on app restart
"""

import json
import time
import streamlit as st
from datetime import date, timedelta
from typing import List
from anthropic import Anthropic
from anthropic import AuthenticationError

from config import DEFAULT_MODEL, LOCAL_SAVE, USER_AGENT
from itinerary import (validate_itinerary_poi_ids,
                       repair_itinerary,
                       extract_json,
                       other_days_unchanged,
                       attach_sources)
from verify import check_and_replace
from agent import run_trip_agent
from storage import load_app_state, load_example_trip, save_app_state, clear_app_state, append_feedback
from agent import reset_trace
from ui import render_trace, render_itinerary_pretty, itinerary_points, itinerary_paths, render_map
from pois import geocode_city, format_poi


# ============================================================
# BYO-key helpers
# ============================================================
def get_anthropic_client() -> Anthropic:
    key = (st.session_state.get("user_anthropic_key") or "").strip()
    if not key:
        st.error("Please enter your Anthropic API key in the sidebar.")
        st.stop()
    return Anthropic(api_key=key)


def maybe_clear_key_after_use() -> None:
    if not st.session_state.get("remember_key", True):
        st.session_state["clear_key_next_run"] = True


def show_agent_error(e: Exception) -> None:
    print("DEBUG agent error:", repr(e))
    if isinstance(e, AuthenticationError):
        st.error("Your Claude API key wasn't accepted. Check it in the sidebar and try again.")
    else:
        st.error("Something went wrong while planning. Please try again, or choose fewer days.")
    st.stop()


# ============================================================
# Streamlit UI
# ============================================================
st.set_page_config(page_title="Trip Planner Capstone", layout="wide")

# Load persisted itinerary (if present)
load_app_state()

st.title("Trip Planner Capstone (Agent + POIs + Optional RAG + Feedback)")
st.caption("BYO-key: Your key is stored in this session’s memory only (st.session_state).")

with st.sidebar:
    st.header("Settings")

    st.subheader("Anthropic (Bring your own key)")
    if st.session_state.pop("clear_key_next_run", False):
        st.session_state["user_anthropic_key"] = ""
    st.text_input("Anthropic API key", type="password", key="user_anthropic_key", help="Starts with sk- ...")
    st.checkbox("Remember for this session", value=True, key="remember_key")
    if st.button("Clear key"):
        st.session_state["user_anthropic_key"] = ""
        st.toast("Cleared key")

    st.subheader("Persistence")
    if LOCAL_SAVE:
        st.checkbox("Autosave itinerary locally (data/app_state.json)", value=True, key="autosave_enabled")
        if st.button("Save now"):
            save_app_state()
            st.toast("Saved.")
    if st.button("Clear saved"):
        clear_app_state()
        st.toast("Cleared.")

    st.subheader("Speed / UX")
    fast_mode = st.checkbox("Fast mode (fewer tool calls)", value=True)
    rag_enabled = st.checkbox("Enable Wikivoyage RAG (slower, may 403)", value=False)
    show_steps = st.checkbox("Show step trace", value=True)

    model = st.text_input("Model", value=DEFAULT_MODEL)
    max_steps = st.slider("Max tool steps", min_value=3, max_value=12, value=(5 if fast_mode else 8))

    user_agent = USER_AGENT

    st.subheader("Map")
    dark_map = st.checkbox("Dark map style", value=False)

tab1, tab2, tab3 = st.tabs(["Plan Trip", "Refine / Regenerate", "Feedback"])

# -------------------------
# Tab 1: Plan (IMPORTANT: itinerary display is OUTSIDE the button handler)
# -------------------------
with tab1:
    colA, colB = st.columns(2)
    with colA:
        city = st.text_input("Destination city", value="Santa Fe, NM")
        days = st.slider("Trip length (days)", 1, 7, 3)
        start_date = st.date_input("Start date", value=date.today(), min_value=date.today())
        end_date = start_date + timedelta(days=days - 1)
        pace = st.selectbox("Pace", ["relaxed", "balanced", "packed"], index=1)
        radius_km = st.slider("POI search radius (km)", 1, 30, 8)
    with colB:
        interests = st.multiselect(
            "Interests (drives POI tags)",
            ["outdoors", "food", "coffee", "museums", "history", "art", "nightlife", "scenic", "shopping", "entertainment", "family", "religious sites", "architecture"],
            default=["outdoors", "food"],
        )
        constraints = st.text_area("Constraints", value="No early mornings. Prefer 1–2 big activities/day.")
        notes = st.text_area("Extra notes", value="Include at least one iconic highlight and one hidden gem.")

    generate_clicked = st.button("Generate itinerary", type="primary")
    if st.button("View example trip"):
        if load_example_trip():
            st.rerun()
        else:
            st.error("The example trip couldn't be loaded.")

    if generate_clicked:
        started = time.time()
        reset_trace()
        client = get_anthropic_client()

        poi_limit = 40 if fast_mode else 30
        rag_k = 4

        if fast_mode:
            tool_rules = f"""
Tooling rules (FAST):
- Call search_pois ONCE at the start with:
  city="{city}", interests={interests}, radius_km={radius_km}, limit={poi_limit}, query=""
- Only call search_pois again if you cannot satisfy a specific slot (keep total calls <= 2).
- If RAG is enabled, call retrieve_guides once with a helpful query (k={rag_k}). If disabled or empty, proceed with sources=[].
"""
        else:
            tool_rules = f"""
Tooling rules:
- Call search_pois at least 2 times with different queries (keep total calls <= 4).
- If RAG is enabled, call retrieve_guides at least once (k={rag_k}). If disabled or empty, proceed with sources=[].
"""

        user_prompt = f"""
You are a trip-planning assistant.

Create a {days}-day itinerary for: {city}
Pace: {pace}
Interests: {interests}
Dates: {start_date:%A %d %B %Y} to {end_date:%A %d %B %Y}
Constraints: {constraints}
Notes: {notes}

Hard rules:
1) You MUST ONLY use POIs you saw from search_pois, referencing them by poi_id.
2) Output MUST be valid JSON (no markdown, no commentary).
3) Keep each block (morning/afternoon/evening) to 1–2 items max. Prefer concise "why".
4) For architecture, prefer widely known landmarks, and say in "why" if a building can only be viewed from outside.
5) In "why" and "notes", write for the traveller. Never mention search results, websites or missing data.
6) Take the season and day of the week into account, but don't state opening hours.

{tool_rules}

JSON schema:
{{
  "title": str,
  "city": str,
  "days": [
    {{
      "day": int,
      "morning": [{{"poi_id": str, "why": str}}],
      "afternoon": [{{"poi_id": str, "why": str}}],
      "evening": [{{"poi_id": str, "why": str}}],
      "notes": str,
      "sources": [{{"chunk_id": str, "source": str}}]
    }}
  ]
}}
"""
        geo = geocode_city(city, user_agent=user_agent)
        if not geo:
            st.error("Couldn't find that place. Check the spelling or try a nearby city.")
            st.stop()
        if geo["place_type"] in ("country", "state"):
            st.warning("That's a whole country or state, so the trip is planned around one central point. A specific city works better (for example, Miami instead of Florida).")

        status = st.status("Starting…", expanded=True) if show_steps else None
        try:
            with st.spinner(f"Planning for {geo['display_name']}…"):
                raw, tool_state = run_trip_agent(
                    client=client,
                    model=model,
                    user_prompt=user_prompt,
                    user_agent=user_agent,
                    max_steps=max_steps,
                    rag_enabled=rag_enabled,
                    status=status,
                )
        except Exception as e:
            show_agent_error(e)
        finally:
            maybe_clear_key_after_use()
            if status is not None:
                status.update(label="Done", state="complete")

        if show_steps:
            render_trace()

        # Parse/validate and SAVE to session_state
        try:
            allowed = dict(tool_state.get("pois", {}))
            if not allowed:
                st.error("No matching places found nearby. Try a larger radius or more interests, or wait a minute and try again.")
                st.stop()

            itin = extract_json(raw)
            bad = validate_itinerary_poi_ids(itin, allowed)
            if bad:
                itin = repair_itinerary(client, model, itin, bad, allowed)
                bad = validate_itinerary_poi_ids(itin, allowed)
            if bad:
                st.error(f"Itinerary referenced unknown poi_id(s) (not returned by tools): {bad}")
                st.stop()

            itin = check_and_replace(client, model, itin, allowed)
            itin = attach_sources(itin, tool_state.get("chunks", {}))
            st.session_state["matched_place"] = tool_state.get("display_name") or geo["display_name"]
            st.session_state["trip_start"] = start_date.isoformat()
            st.session_state["itinerary"] = itin
            st.session_state["allowed_pois"] = allowed
            st.session_state["city_key"] = tool_state.get("city_key", city.strip().lower())
            st.session_state["center"] = tool_state.get("center", {})

            save_app_state()
            st.success(f"Itinerary ready in {time.time() - started:.0f} seconds.")

        except Exception as e:
            st.error(f"Could not parse/validate itinerary JSON: {e}")
            with st.expander("Raw output"):
                st.code(raw)

    # ✅ ALWAYS render saved itinerary if present (so map dropdown reruns don't wipe everything)
    itin = st.session_state.get("itinerary")
    allowed = st.session_state.get("allowed_pois", {})
    center = st.session_state.get("center", {})

    if itin and allowed:
        st.divider()
        if st.session_state.get("matched_place"):
            st.caption(f"Planning for: {st.session_state['matched_place']}")
        render_itinerary_pretty(itin, allowed)

        st.subheader("Map")
        day_options = ["All"] + [d.get("day") for d in itin.get("days", []) if d.get("day") is not None]

        # ✅ FIX: if options change, reset invalid selection key so UI doesn't blank/error
        if "map_day_filter_plan" in st.session_state and st.session_state["map_day_filter_plan"] not in day_options:
            del st.session_state["map_day_filter_plan"]

        day_filter = st.selectbox("Map: show day", options=day_options, index=0, key="map_day_filter_plan")
        df = None if day_filter == "All" else int(day_filter)

        pts = itinerary_points(itin, allowed, df)
        paths = itinerary_paths(itin, allowed, df)
        render_map(pts, paths, center, dark=dark_map)

        c1, c2 = st.columns([1, 2])
        with c1:
            st.download_button(
                "Download itinerary.json",
                data=json.dumps(itin, ensure_ascii=False, indent=2),
                file_name="itinerary.json",
                mime="application/json",
            )
        with c2:
            with st.expander("Raw / JSON output", expanded=False):
                st.json(itin)
    else:
        st.info("No saved itinerary yet. Generate one above (or enable Autosave and reload).")

# -------------------------
# Tab 2: Refine / Regenerate
# -------------------------
with tab2:
    itin = st.session_state.get("itinerary")
    allowed_prev = st.session_state.get("allowed_pois", {})
    center_prev = st.session_state.get("center", {})

    if not itin or not allowed_prev:
        st.info("Generate an itinerary first.")
    else:
        st.subheader("Current itinerary")
        render_itinerary_pretty(itin, allowed_prev)

        st.subheader("Map")
        day_options = ["All"] + [d.get("day") for d in itin.get("days", []) if d.get("day") is not None]
        if "map_day_filter_refine" in st.session_state and st.session_state["map_day_filter_refine"] not in day_options:
            del st.session_state["map_day_filter_refine"]
        day_filter = st.selectbox("Map: show day", options=day_options, index=0, key="map_day_filter_refine")
        df = None if day_filter == "All" else int(day_filter)
        pts = itinerary_points(itin, allowed_prev, df)
        paths = itinerary_paths(itin, allowed_prev, df)
        render_map(pts, paths, center_prev, dark=dark_map)

        st.divider()
        colL, colR = st.columns(2)

        with colL:
            st.markdown("### Refine entire itinerary")
            refine = st.text_input("Refinement request", value="Make it more outdoorsy, keep evenings chill, and reduce walking.")
            if st.button("Apply refinement"):
                reset_trace()
                client = get_anthropic_client()
                status = st.status("Refining…", expanded=True) if show_steps else None
                try:
                    refine_prompt = f"""
You will edit an existing itinerary JSON for: {itin.get("city","")}.

Hard rules:
- Keep the same JSON schema.
- You MUST ONLY use poi_id values already in the Existing JSON or obtained via search_pois.
- If you need alternatives, call search_pois (keep total calls <= 2 in fast mode).
- If RAG enabled, you may call retrieve_guides once; if empty/disabled, sources=[] is fine.
- Output JSON only.

Refinement request: {refine}

Existing JSON:
{json.dumps(itin, ensure_ascii=False)}
"""
                    with st.spinner("Refining…"):
                        raw2, tool_state2 = run_trip_agent(
                            client=client,
                            model=model,
                            user_prompt=refine_prompt,
                            user_agent=user_agent,
                            max_steps=max_steps,
                            rag_enabled=rag_enabled,
                            status=status,
                        )
                except Exception as e:
                    show_agent_error(e)
                finally:
                    maybe_clear_key_after_use()
                    if status is not None:
                        status.update(label="Done", state="complete")

                if show_steps:
                    render_trace()

                try:
                    itin2 = extract_json(raw2)
                    allowed = dict(allowed_prev)
                    allowed.update(tool_state2.get("pois", {}))

                    bad = validate_itinerary_poi_ids(itin2, allowed)
                    if bad:
                        itin2 = repair_itinerary(client, model, itin2, bad, allowed)
                        bad = validate_itinerary_poi_ids(itin2, allowed)
                    if bad:
                        st.error(f" Refined itinerary referenced unknown poi_id(s) (not returned by tools): {bad}")
                        st.stop()

                    itin2 = check_and_replace(client, model, itin2, allowed)
                    itin2 = attach_sources(itin2, tool_state2.get("chunks", {}), itin)
                    st.session_state["itinerary"] = itin2
                    st.session_state["allowed_pois"] = allowed
                    st.session_state["center"] = tool_state2.get("center", center_prev)
                    st.session_state["city_key"] = tool_state2.get("city_key", st.session_state.get("city_key", ""))

                    save_app_state()
                    st.success("Itinerary updated and saved.")
                    render_itinerary_pretty(itin2, allowed)

                except Exception as e:
                    st.error(f"Could not parse/validate refined JSON: {e}")
                    with st.expander("Raw output"):
                        st.code(raw2)

        with colR:
            st.markdown("### Regenerate just one day")
            day_nums = [int(d.get("day")) for d in (itin.get("days") or []) if d.get("day") is not None]
            if not day_nums:
                st.info("No day numbers found in itinerary.")
            else:
                target_day = st.selectbox("Which day?", options=sorted(day_nums), index=0)
                day_request = st.text_area(
                    "Day-specific request",
                    value="Swap in a different afternoon activity and add a cozy dinner option; keep walking minimal.",
                    height=120,
                )
                if st.button("Regenerate Day"):
                    reset_trace()
                    client = get_anthropic_client()
                    status = st.status("Regenerating…", expanded=True) if show_steps else None
                    try:
                        regen_prompt = f"""
You will edit an existing itinerary JSON for: {itin.get("city","")}.

Goal: ONLY modify the content of day == {target_day}. All other days must remain EXACTLY unchanged.
If you need alternatives, call search_pois (keep total calls <= 2 in fast mode).
If RAG enabled, you may call retrieve_guides once; if empty/disabled, sources=[] is fine.

Hard rules:
- Keep the same JSON schema.
- You MUST ONLY use poi_id values already in the Existing JSON or obtained via search_pois.
- Output JSON only.

Day-specific request: {day_request}

Existing JSON:
{json.dumps(itin, ensure_ascii=False)}
"""
                        with st.spinner(f"Regenerating Day {target_day}…"):
                            raw3, tool_state3 = run_trip_agent(
                                client=client,
                                model=model,
                                user_prompt=regen_prompt,
                                user_agent=user_agent,
                                max_steps=max_steps,
                                rag_enabled=rag_enabled,
                                status=status,
                            )
                    except Exception as e:
                        show_agent_error(e)
                    finally:
                        maybe_clear_key_after_use()
                        if status is not None:
                            status.update(label="Done", state="complete")

                    if show_steps:
                        render_trace()

                    try:
                        itin3 = extract_json(raw3)
                        allowed = dict(allowed_prev)
                        allowed.update(tool_state3.get("pois", {}))

                        bad = validate_itinerary_poi_ids(itin3, allowed)
                        if bad:
                            itin3 = repair_itinerary(client, model, itin3, bad, allowed)
                            bad = validate_itinerary_poi_ids(itin3, allowed)
                        if bad:
                            st.error(f" Day-regenerated itinerary referenced unknown poi_id(s) (not returned by tools): {bad}")
                            st.stop()

                        ok, changed_days = other_days_unchanged(itin, itin3, target_day=int(target_day))
                        if not ok:
                            st.error(f"Model changed other day(s) too: {changed_days}. Not applying.")
                            st.stop()

                        itin3 = check_and_replace(client, model, itin3, allowed)
                        itin3 = attach_sources(itin3, tool_state3.get("chunks", {}), itin)
                        st.session_state["itinerary"] = itin3
                        st.session_state["allowed_pois"] = allowed
                        st.session_state["center"] = tool_state3.get("center", center_prev)
                        st.session_state["city_key"] = tool_state3.get("city_key", st.session_state.get("city_key", ""))

                        save_app_state()
                        st.success(f"Updated Day {target_day} and saved.")
                        render_itinerary_pretty(itin3, allowed)

                    except Exception as e:
                        st.error(f"Could not parse/validate day-regenerated JSON: {e}")
                        with st.expander("Raw output"):
                            st.code(raw3)

# -------------------------
# Tab 3: Feedback
# -------------------------
with tab3:
    itin = st.session_state.get("itinerary")
    allowed_pois = st.session_state.get("allowed_pois", {})
    city_key = st.session_state.get("city_key", "")

    if not itin or not allowed_pois:
        st.info("Generate an itinerary first.")
    else:
        st.subheader("Vote on places")
        st.caption("Votes are shared. Once a place has 3, they affect how it ranks in everyone's future trips.")

        referenced: List[str] = []
        for day in itin.get("days", []) or []:
            for block in ["morning", "afternoon", "evening"]:
                for item in day.get(block, []) or []:
                    if item.get("poi_id"):
                        referenced.append(item["poi_id"])
        referenced = list(dict.fromkeys(referenced))

        if not referenced:
            st.info("No POIs found in itinerary JSON.")
        else:
            voted = st.session_state.setdefault("voted", {})

            for pid in referenced:
                p = allowed_pois.get(pid, {})
                name = p.get("name", pid)
                url = p.get("url", "")
                my_vote = voted.get(pid)

                cols = st.columns([5, 1, 1])
                with cols[0]:
                    line = f"**{format_poi(pid, allowed_pois)}**"
                    if url:
                        line += f"  \n[Visit website]({url})"
                    st.markdown(line)
                    if my_vote:
                        st.caption(f"You voted {my_vote}")

                if cols[1].button("👍", key=f"up_{pid}", disabled=bool(my_vote)):
                    append_feedback({"city_key": city_key, "poi_id": pid, "vote": "up"})
                    voted[pid] = "👍"
                    st.rerun()

                if cols[2].button("👎", key=f"down_{pid}", disabled=bool(my_vote)):
                    append_feedback({"city_key": city_key, "poi_id": pid, "vote": "down"})
                    voted[pid] = "👎"
                    st.rerun()
