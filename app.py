"""Streamlit front-end for the CrewAI Researcher-Writer-Reviewer workflow."""
import re
from datetime import datetime

import streamlit as st

from crew_logic import (
    DEFAULT_BASE_URL,
    DEFAULT_MODEL,
    MissingTopicError,
    ModelConnectionError,
    run_crew,
)

st.set_page_config(page_title="CrewAI Report Generator", page_icon="📝", layout="wide")

st.title("📝 CrewAI Researcher → Writer → Reviewer")
st.caption("A sequential multi-agent workflow running on a local Ollama model.")

with st.sidebar:
    st.header("⚙️ Settings")
    model = st.text_input("Ollama model", value=DEFAULT_MODEL,
                          help="Must already be pulled, e.g. `ollama pull llama3.2`")
    base_url = st.text_input("Ollama URL", value=DEFAULT_BASE_URL)
    st.markdown("---")
    st.markdown(
        "**Pipeline**\n1. 🔎 Researcher → evidence brief\n"
        "2. ✍️ Writer → structured report\n"
        "3. ✅ Reviewer → refined final report"
    )

topic = st.text_input("Research topic", placeholder="e.g. Impact of renewable energy on rural India")
run = st.button("🚀 Generate Report", type="primary")

if run:
    try:
        with st.spinner("Agents are working... this can take a few minutes on local models."):
            st.session_state["result"] = run_crew(topic, model.strip(), base_url.strip())
    except MissingTopicError as e:
        st.warning(f"⚠️ {e}")
    except ModelConnectionError as e:
        st.error(f"🔌 Model connection error: {e}")
    except Exception as e:  # unexpected failures
        st.error(f"❌ Something went wrong while running the crew: {e}")

result = st.session_state.get("result")
if result:
    st.success("Report generated successfully.")

    st.subheader("📄 Final Reviewed Report")
    st.markdown(result["final"])

    safe = re.sub(r"[^a-zA-Z0-9]+", "_", result["topic"]).strip("_")[:40] or "report"
    st.download_button(
        label="⬇️ Download report (.md)",
        data=result["final"],
        file_name=f"{safe}_{datetime.now():%Y%m%d_%H%M}.md",
        mime="text/markdown",
    )

    with st.expander("🔎 Researcher output (evidence brief)"):
        st.markdown(result["research"])
    with st.expander("✍️ Writer output (draft report)"):
        st.markdown(result["draft"])
