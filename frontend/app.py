"""AuroraStay Policy Assistant - staff-facing UI (Streamlit)."""
import os

import requests
import streamlit as st

BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:7860").rstrip("/")

EXAMPLES = [
    "What time can I check in at ASH-CHI Loop, and when do I need to be out?",
    "I have a flexible reservation for next Friday. How late can I cancel without being charged?",
    "I have a service dog at ASH-BOS Harbor. Do I pay the pet fee?",
    "My card still shows a pending incidental hold after checkout. Was I charged twice?",
]

st.set_page_config(page_title="AuroraStay Policy Assistant", page_icon="🏨", layout="wide")
st.title("🏨 AuroraStay Policy Assistant")
st.caption("Internal proof of concept. Answers come only from AuroraStay policy documents. "
           "Always confirm the live property profile and the guest's confirmation before quoting.")

with st.sidebar:
    st.header("Settings")
    k = st.slider("Policy passages to retrieve", min_value=3, max_value=10, value=6)
    st.header("Example questions")
    for ex in EXAMPLES:
        if st.button(ex, use_container_width=True):
            st.session_state["question"] = ex
    st.divider()
    try:
        health = requests.get(BACKEND_URL, timeout=10).json()
        st.success(f"Backend ready · {health.get('chunks_indexed')} passages indexed")
    except Exception:
        st.warning("Backend is starting up or unreachable.")

question = st.text_area("Guest question", key="question", height=100,
                        placeholder="e.g. Is breakfast included at ASH-SEA Pike, and what does parking cost?")

if st.button("Get answer", type="primary") and question.strip():
    with st.spinner("Searching policies and drafting an answer..."):
        try:
            resp = requests.post(f"{BACKEND_URL}/v1/answer", json={"question": question, "k": k}, timeout=120)
            resp.raise_for_status()
            data = resp.json()
        except Exception as exc:
            st.error(f"Request failed: {exc}")
            st.stop()

    st.subheader("Answer")
    st.markdown(data["answer"])
    st.caption(f"Generated in {data['latency_s']} s from {len(data['sources'])} policy passages.")

    st.subheader("Supporting sources")
    for i, src in enumerate(data["sources"], 1):
        with st.expander(f"[{i}] {src['policy_code']} · {src['document']} · {src['section']} · p.{src['pages']}"):
            st.text(src["text"])
