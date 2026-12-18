"""Streamlit front end for the hosted multilingual research demo."""

from __future__ import annotations

import logging
import os
import sys
from uuid import uuid4
from pathlib import Path

import streamlit as st

PROJECT_ROOT = Path(__file__).resolve().parents[1]
REPOSITORY_ROOT = PROJECT_ROOT.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from polyglot.config import Config  # noqa: E402
from polyglot.generation.prompts import LANGUAGE_NAMES  # noqa: E402
from polyglot.generation.llm import EchoClient  # noqa: E402
from research_view import library, passage, search  # noqa: E402
from polyglot.pipeline import ResearchAssistant  # noqa: E402

st.set_page_config(
    page_title="Polyglot · Multilingual Research Assistant",
    page_icon=":material/language:",
    layout="wide",
)

# Secrets are configured in Streamlit Cloud's app settings. Only the keys the
# LLM client actually needs are copied into the process environment.
for secret_name in (
    "ANTHROPIC_API_KEY",
    "OPENAI_API_KEY",
    "OPENAI_BASE_URL",
    "POLYGLOT__GENERATION__PROVIDER",
    "POLYGLOT__GENERATION__MODEL",
):
    try:
        if secret_name in st.secrets:
            os.environ[secret_name] = str(st.secrets[secret_name])
    except Exception:
        # Local runs without a secrets.toml are supported.
        pass

if "POLYGLOT__GENERATION__PROVIDER" not in os.environ:
    if os.environ.get("ANTHROPIC_API_KEY"):
        os.environ["POLYGLOT__GENERATION__PROVIDER"] = "anthropic"
    elif os.environ.get("OPENAI_API_KEY"):
        os.environ["POLYGLOT__GENERATION__PROVIDER"] = "openai"


@st.cache_resource(show_spinner=False)
def get_assistant(config_path: str) -> ResearchAssistant:
    cfg = Config.load(config_path)
    if cfg.generation.provider == "openai" and not os.getenv("POLYGLOT__GENERATION__MODEL"):
        cfg.generation.model = "gpt-4o-mini"
    if not cfg.storage.index_dir.is_absolute():
        cfg.storage.index_dir = (REPOSITORY_ROOT / cfg.storage.index_dir).resolve()

    index_file = cfg.storage.index_dir / "chunks.jsonl"
    if index_file.exists():
        assistant = ResearchAssistant.load(cfg)
        assistant.embedder.load()
        return assistant

    # Build a small, multilingual sample index on first launch. This makes a
    # fresh Streamlit deployment usable without a separate CLI/bootstrap step.
    assistant = ResearchAssistant(cfg)
    assistant.ingest([PROJECT_ROOT / "demo" / "corpus"])
    return assistant


def handle_request():
    """Only read passages that are already indexed. Never open a client-supplied path."""
    request = st.session_state.workspace.request
    try:
        if "document" in request:
            passages = [
                passage(chunk) for chunk in assistant.vector_store.chunks
                if chunk.doc_id == request["document"]
            ]
            response = {"passages": passages}
        else:
            response = {"result": search(assistant, request)}
    except Exception:
        logging.exception("Research request failed")
        response = {"error": "Could not complete this request. Try again or check the app logs."}
    st.session_state.response = {**response, "id": uuid4().hex}


assets = PROJECT_ROOT / "app"
workspace = st.components.v2.component(
    "polyglot_workspace",
    html='<div id="workspace"></div><template>' + (assets / "globe.svg").read_text() + '</template>',
    css=(assets / "workspace.css").read_text(),
    js=(assets / "workspace.js").read_text(),
)

try:
    with st.spinner("Preparing the multilingual index…"):
        assistant = get_assistant(str(PROJECT_ROOT / "streamlit_config.yaml"))
        extracts = isinstance(assistant.answerer.client, EchoClient)
except Exception:
    logging.exception("Workspace initialization failed")
    st.error("Could not load the research index. Check the index configuration and app logs.")
    st.stop()

st.html("""<style>
    [data-testid="stHeader"] { display:none }
    [data-testid="stMainBlockContainer"] { padding:0; max-width:none }
    [data-testid="stMainBlockContainer"] > div { gap:0 }
</style>""")
workspace(
    key="workspace",
    data={
        "documents": library(assistant.vector_store.chunks),
        "languages": LANGUAGE_NAMES,
        "backend": assistant.embedder.backend,
        "extracts": extracts,
        "provider": assistant.cfg.generation.provider,
        "response": st.session_state.get("response"),
    },
    on_request_change=handle_request,
)
