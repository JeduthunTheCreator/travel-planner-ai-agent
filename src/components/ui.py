# ============================================================
# Trace (show steps + timings)
# ============================================================
import time
import json
import streamlit as st
import numpy as np
import pydeck as pdk
from config import MAP_STYLE_LIGHT, MAP_STYLE_DARK, FAST_CHANGING
from typing import Any, Dict, Optional, List
from pois import format_poi
from datetime import date, timedelta


def render_trace() -> None:
    with st.expander("Show execution trace", expanded=False):
        trace = st.session_state.get("trace", [])
        if not trace:
            st.caption("No trace yet.")
            return
        for ev in trace:
            ts = time.strftime("%H:%M:%S", time.localtime(ev["ts"]))
            if ev["kind"] == "model_call":
                st.markdown(f"**{ts}** 🤖 model_call — step **{ev.get('step')}**")
            elif ev["kind"] == "tool_call":
                st.markdown(f"**{ts}** 🔧 tool_call `{ev.get('name')}`")
                st.code(json.dumps(ev.get("args", {}), indent=2))
            elif ev["kind"] == "tool_result":
                st.markdown(f"**{ts}** ✅ tool_result `{ev.get('name')}` in **{ev.get('elapsed_s')}s**")
            elif ev["kind"] == "tool_error":
                st.markdown(f"**{ts}** ❌ tool_error `{ev.get('name')}` in **{ev.get('elapsed_s')}s**")
                st.code(ev.get("error", ""))
            elif ev["kind"] == "note":
                st.markdown(f"**{ts}** 📝 {ev.get('message')}")


# ============================================================
# Itinerary rendering (nice UI)
# ============================================================


def render_itinerary_pretty(itin: Dict[str, Any], allowed: Dict[str, Any]) -> None:
    st.subheader(itin.get("title") or "Itinerary")
    st.caption(itin.get("city", ""))
    trip_start = st.session_state.get("trip_start")

    for day in itin.get("days", []) or []:
        dnum = day.get("day")
        heading = f"### Day {dnum}"
        if trip_start and dnum:
            day_date = date.fromisoformat(trip_start) + timedelta(days=int(dnum) - 1)
            heading += f" · {day_date:%A} {day_date.day} {day_date:%B}"
        st.markdown(heading)
        cols = st.columns(3)
        for i, block in enumerate(["morning", "afternoon", "evening"]):
            with cols[i]:
                st.markdown(f"**{block.title()}**")
                items = day.get(block, []) or []
                if not items:
                    st.caption("—")
                for item in items[:4]:
                    pid = item.get("poi_id", "")
                    why = (item.get("why") or "").strip()
                    st.markdown(f"- **{format_poi(pid, allowed)}**  \n  {why}")
                    place = allowed.get(pid, {})
                    category = place.get("category", "")
                    if place.get("status") == "closed":
                        st.warning("Google lists this place as closed.")
                    elif place.get("status") == "unknown" and (
                        category.split(":")[-1] in FAST_CHANGING or category.startswith("shop:")
                    ):
                        st.caption("⚠️ Couldn't confirm this place is open. Check before you go.")

        notes = (day.get("notes") or "").strip()
        if notes:
            st.caption(notes)

        sources = day.get("sources") or []
        links = {s["url"]: s["source"] for s in sources if s.get("url")}
        if links:
            with st.expander("Sources", expanded=False):
                for url, title in links.items():
                    st.markdown(f"- [{title} on Wikivoyage]({url})")


# ============================================================
# Map helpers (smaller dots that scale + stable UI)
# ============================================================
def itinerary_points(itin: Dict[str, Any], allowed: Dict[str, Any], day_filter: Optional[int] = None) -> List[Dict[str, Any]]:
    pts = []
    for day in itin.get("days", []) or []:
        dnum = int(day.get("day", -1))
        if day_filter is not None and dnum != day_filter:
            continue
        for block in ["morning", "afternoon", "evening"]:
            for item in day.get(block, []) or []:
                pid = item.get("poi_id")
                if not pid:
                    continue
                p = allowed.get(pid)
                if not p:
                    continue
                pts.append(
                    {
                        "day": dnum,
                        "block": block,
                        "poi_id": pid,
                        "name": p.get("name", pid),
                        "category": p.get("category", ""),
                        "lat": float(p.get("lat")),
                        "lon": float(p.get("lon")),
                    }
                )
    return pts


def itinerary_paths(itin: Dict[str, Any], allowed: Dict[str, Any], day_filter: Optional[int] = None) -> List[Dict[str, Any]]:
    out = []
    for day in itin.get("days", []) or []:
        dnum = int(day.get("day", -1))
        if day_filter is not None and dnum != day_filter:
            continue

        coords = []
        for block in ["morning", "afternoon", "evening"]:
            items = day.get(block, []) or []
            if not items:
                continue
            pid = (items[0] or {}).get("poi_id")
            p = allowed.get(pid) if pid else None
            if p and p.get("lat") is not None and p.get("lon") is not None:
                coords.append([float(p["lon"]), float(p["lat"])])

        if len(coords) >= 2:
            out.append({"day": dnum, "path": coords})
    return out


def _approx_zoom(points: List[Dict[str, Any]]) -> int:
    lats = [p["lat"] for p in points]
    lons = [p["lon"] for p in points]
    lat_span = max(lats) - min(lats)
    lon_span = max(lons) - min(lons)
    span = max(lat_span, lon_span)
    if span < 0.01:
        return 14
    if span < 0.03:
        return 13
    if span < 0.08:
        return 12
    if span < 0.18:
        return 11
    if span < 0.35:
        return 10
    return 9


def render_map(points: List[Dict[str, Any]], paths: List[Dict[str, Any]], center: Dict[str, Any], dark: bool) -> None:
    if not points:
        st.info("No mappable POIs yet.")
        return

    clat = center.get("lat")
    clon = center.get("lon")
    if clat is None or clon is None:
        clat = float(np.mean([p["lat"] for p in points]))
        clon = float(np.mean([p["lon"] for p in points]))

    zoom = _approx_zoom(points)
    view_state = pdk.ViewState(latitude=clat, longitude=clon, zoom=zoom, pitch=0)

    # ✅ FIX: Smaller dots that still scale with zoom:
    # - radius is in meters (so it scales naturally)
    # - clamp pixel sizes, so it never gets huge or vanishes
    point_layer = pdk.Layer(
        "ScatterplotLayer",
        data=points,
        get_position="[lon, lat]",
        get_radius=35,             # meters (smaller than before)
        radius_min_pixels=3,       # never disappear
        radius_max_pixels=10,      # never huge
        get_fill_color=[0, 120, 255, 190],
        get_line_color=[255, 255, 255, 220],
        line_width_min_pixels=1,
        pickable=True,
    )

    layers = [point_layer]

    if paths:
        layers.append(
            pdk.Layer(
                "PathLayer",
                data=paths,
                get_path="path",
                get_color=[255, 80, 80, 170],
                width_min_pixels=2,
                width_max_pixels=4,
                pickable=False,
            )
        )

    tooltip = {"text": "{name}\nDay {day} • {block}\n{category}\n{poi_id}"}
    deck = pdk.Deck(
        layers=layers,
        initial_view_state=view_state,
        tooltip=tooltip,
        map_style=(MAP_STYLE_DARK if dark else MAP_STYLE_LIGHT),
    )
    st.pydeck_chart(deck, use_container_width=True)
