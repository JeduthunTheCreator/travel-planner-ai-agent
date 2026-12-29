# ============================================================
# Wikivoyage RAG (optional)
# ============================================================
import os
import requests
import re
import streamlit as st
import numpy as np
from typing import Any, Dict, Optional, List
from config import WIKIVOYAGE_API
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity


@st.cache_data(ttl=7 * 24 * 3600)
def wikivoyage_resolve_title(city: str, user_agent: str) -> Optional[str]:
    params = {"action": "query", "list": "search", "srsearch": city, "srlimit": 1, "format": "json"}
    r = requests.get(WIKIVOYAGE_API, params=params, headers=wikimedia_headers(user_agent), timeout=15)
    if r.status_code == 403:
        return None
    r.raise_for_status()
    hits = (r.json().get("query", {}).get("search") or [])
    return hits[0]["title"] if hits else None


@st.cache_data(ttl=7 * 24 * 3600)
def wikivoyage_plaintext(title: str, user_agent: str) -> str:
    params = {"action": "parse", "page": title, "prop": "text", "format": "json"}
    r = requests.get(WIKIVOYAGE_API, params=params, headers=wikimedia_headers(user_agent), timeout=20)
    if r.status_code == 403:
        return ""
    r.raise_for_status()
    html = r.json()["parse"]["text"]["*"]

    text = re.sub(r"<(script|style).*?>.*?</\\1>", " ", html, flags=re.S | re.I)
    text = re.sub(r"<br\\s*/?>", "\n", text, flags=re.I)
    text = re.sub(r"</p\\s*>", "\n\n", text, flags=re.I)
    text = re.sub(r"<.*?>", " ", text, flags=re.S)
    text = re.sub(r"\\s+", " ", text).strip()
    return text


def chunk_text(text: str, max_chars: int = 850, min_chars: int = 240) -> List[str]:
    raw = [p.strip() for p in text.split("\n\n") if p.strip()]
    chunks, buf = [], ""
    for p in raw:
        if len(buf) + len(p) + 2 <= max_chars:
            buf = (buf + "\n\n" + p).strip()
        else:
            if len(buf) >= min_chars:
                chunks.append(buf)
            buf = p
    if buf and len(buf) >= min_chars:
        chunks.append(buf)
    return chunks


def get_city_rag_index(city: str, user_agent: str) -> Dict[str, Any]:
    cache = st.session_state.setdefault("_rag_cache", {})
    if city in cache:
        return cache[city]

    title = wikivoyage_resolve_title(city, user_agent=user_agent)
    if not title:
        cache[city] = {"title": None, "chunks": [], "vectorizer": None, "X": None}
        return cache[city]

    text = wikivoyage_plaintext(title, user_agent=user_agent)
    chunks = chunk_text(text) if text else []
    if not chunks:
        cache[city] = {"title": title, "chunks": [], "vectorizer": None, "X": None}
        return cache[city]

    vectorizer = TfidfVectorizer(stop_words="english", max_features=30000)
    X = vectorizer.fit_transform(chunks)

    cache[city] = {"title": title, "chunks": chunks, "vectorizer": vectorizer, "X": X}
    return cache[city]


def rag_retrieve(city: str, query: str, user_agent: str, k: int = 4) -> List[Dict[str, Any]]:
    idx = get_city_rag_index(city, user_agent=user_agent)
    if not idx.get("title") or idx.get("vectorizer") is None or idx.get("X") is None:
        return []

    vectorizer: TfidfVectorizer = idx["vectorizer"]
    X = idx["X"]
    q = vectorizer.transform([query])
    sims = cosine_similarity(q, X).ravel()

    topk = np.argsort(-sims)[: max(1, min(k, 8))]
    return [
        {"chunk_id": f"{idx['title']}__{int(j)}", "source": idx["title"], "text": idx["chunks"][int(j)], "score": float(sims[int(j)])}
        for j in topk
        if sims[int(j)] > 0
    ]

# ============================================================
# Wikimedia headers (fixes Wikivoyage 403)
# ============================================================


def wikimedia_headers(user_agent: str) -> Dict[str, str]:
    ua = (user_agent or "").strip() or f"trip-planner-capstone/1.0 ({os.getenv('CONTACT_EMAIL')})"
    return {"User-Agent": ua, "Accept": "application/json"}
