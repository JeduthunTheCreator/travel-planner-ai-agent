# ============================================================
# Tools (model calls these)
# ============================================================
import time
import json
import streamlit as st
from typing import Tuple
from pois import fetch_pois
from guides import rag_retrieve
from storage import feedback_boost_map
from anthropic import Anthropic
from typing import Any, Dict, Optional, List
from urllib.parse import quote


def tool_search_pois(city: str, interests: List[str], radius_km: float, limit: int, query: str, user_agent: str) -> Dict[str, Any]:
    data = fetch_pois(city=city, interests=tuple(interests), radius_km=radius_km, limit=200, user_agent=user_agent)
    if data.get("error") or not data.get("pois"):
        print("DEBUG search error:", repr(data.get("error")), "| city:", city, "| interests:", interests)
        fetch_pois.clear()
    city_key = data.get("city_key", city.strip().lower())
    boost = feedback_boost_map(city_key)

    pois = data.get("pois", [])
    if query.strip():
        q = query.lower().strip()
        for p in pois:
            p["_match"] = 1 if q in (p.get("name", "").lower()) else 0
    else:
        for p in pois:
            p["_match"] = 1
    for p in pois:
        p["_boost"] = float(boost.get(p["poi_id"], 0.0))

    pois = sorted(pois, key=lambda p: (p["_match"], p["_boost"]), reverse=True)
    pois = pois[: max(1, min(limit, 60))]

    for p in pois:
        p.pop("_match", None)
        p.pop("_boost", None)

    return {
        "city_key": city_key,
        "display_name": data.get("display_name", city),
        "center": {"lat": data.get("lat"), "lon": data.get("lon")},
        "pois": pois,
        "error": data.get("error", ""),
    }


def tool_retrieve_guides(city: str, query: str, k: int, user_agent: str, enabled: bool) -> Dict[str, Any]:
    if not enabled:
        return {"city": city, "hits": [], "note": "RAG disabled by user."}
    hits = rag_retrieve(city=city, query=query, user_agent=user_agent, k=k)
    return {"city": city, "hits": hits, "note": "If hits empty, proceed with sources=[]"}


# STRICT MODE: required must include every property key
TOOLS = [
    {
        "name": "search_pois",
        "description": "Find POIs near a city. Returns poi_id, name, category, lat/lon, url. Use poi_id in the itinerary.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "interests": {"type": "array", "items": {"type": "string"}},
                "radius_km": {"type": "number", "description": "Number of kilometers, from 1 to 50"},
                "limit": {"type": "integer", "description": "Maximum number of POIs to return, from 1 to 60"},
                "query": {"type": "string"},
            },
            "required": ["city", "interests", "radius_km", "limit", "query"],
            "additionalProperties": False,
        },
    },
    {
        "name": "retrieve_guides",
        "description": "Retrieve relevant Wikivoyage snippets for the city (RAG). Returns chunk_id, source, text, score.",
        "strict": True,
        "input_schema": {
            "type": "object",
            "properties": {
                "city": {"type": "string"},
                "query": {"type": "string"},
                "k": {"type": "integer", "description": "Number of snippets, from 1 to 10"},
            },
            "required": ["city", "query", "k"],
            "additionalProperties": False,
        },
    }
]


def call_tool(name: str, args: Dict[str, Any], *, user_agent: str, tool_state: Dict[str, Any], rag_enabled: bool) -> str:
    t0 = time.time()
    trace_event("tool_call", {"name": name, "args": args})

    try:
        if name == "search_pois":
            result = tool_search_pois(
                city=args["city"],
                interests=args["interests"],
                radius_km=max(1, min(float(args["radius_km"]), 50)),
                limit=max(1, min(int(args["limit"]), 60)),
                query=args["query"],
                user_agent=user_agent,
            )
            print("search_pois returned", len(result.get("pois", [])), "POIs", result.get("error", ""))
            for p in result.get("pois", []):
                tool_state.setdefault("pois", {})[p["poi_id"]] = p

            tool_state["city_key"] = result.get("city_key", tool_state.get("city_key", ""))
            tool_state["display_name"] = result.get("display_name", tool_state.get("display_name", ""))
            tool_state["center"] = result.get("center", tool_state.get("center", {}))

            out = json.dumps(result, ensure_ascii=False)

        elif name == "retrieve_guides":
            result = tool_retrieve_guides(
                city=args["city"],
                query=args["query"],
                k=max(1, min(int(args["k"]), 10)),
                user_agent=user_agent,
                enabled=rag_enabled,
            )
            for h in result.get("hits", []):
                title = h.get("source", "")
                tool_state.setdefault("chunks", {})[h["chunk_id"]] = {
                    "chunk_id": h["chunk_id"],
                    "source": title,
                    "url": f"https://en.wikivoyage.org/wiki/{quote(title.replace(' ', '_'))}",
                    "text": h.get("text", "")[:300],
                }
            out = json.dumps(result, ensure_ascii=False)

        else:
            out = json.dumps({"error": f"Unknown tool: {name}"}, ensure_ascii=False)

        trace_event("tool_result", {"name": name, "elapsed_s": round(time.time() - t0, 3)})
        return out

    except Exception as e:
        print("TOOL ERROR:", name, repr(e))
        trace_event("tool_error", {"name": name, "elapsed_s": round(time.time() - t0, 3), "error": str(e)})
        return json.dumps({"error": str(e)}, ensure_ascii=False)


def run_trip_agent(
    client: Anthropic,
    model: str,
    user_prompt: str,
    user_agent: str,
    max_steps: int,
    rag_enabled: bool,
    status: Optional[Any] = None,
) -> Tuple[str, Dict[str, Any]]:
    messages: List[Dict[str, Any]] = [{"role": "user", "content": user_prompt}]
    tool_state: Dict[str, Any] = {"pois": {}, "chunks": {}, "center": {}}

    for step in range(1, max_steps + 1):
        trace_event("model_call", {"step": step})
        if status is not None:
            status.update(label=f"Model step {step}/{max_steps}", state="running")
            status.write("Calling model…")

        resp = client.messages.create(model=model, max_tokens=4096, tools=TOOLS, messages=messages)
        if resp.stop_reason == "max_tokens":
            raise RuntimeError("Response was cut off; increase max_tokens.")
        messages.append({"role": "assistant", "content": resp.content})

        tool_calls = [b for b in resp.content if b.type == "tool_use"]
        if not tool_calls:
            if status is not None:
                status.update(label="Done", state="complete")
            return "".join(b.text for b in resp.content if b.type == "text"), tool_state

        tool_results = []
        for tc in tool_calls:
            if status is not None:
                status.write(f"Tool: `{tc.name}`")

            output_str = call_tool(
                tc.name,
                tc.input,
                user_agent=user_agent,
                tool_state=tool_state,
                rag_enabled=rag_enabled,
            )

            tool_results.append({"type": "tool_result", "tool_use_id": tc.id, "content": output_str})
        messages.append({"role": "user", "content": tool_results})

    raise RuntimeError("Agent hit max_steps; enable Fast mode, reduce constraints, or increase max_steps.")


# ============================================================
# Trace (show steps + timings)
# ============================================================
def reset_trace() -> None:
    st.session_state["trace"] = []


def trace_event(kind: str, data: Dict[str, Any]) -> None:
    st.session_state.setdefault("trace", []).append({"ts": time.time(), "kind": kind, **data})