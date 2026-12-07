"""MAIM Copilot — By A35

Streamlit front end for the MAIM RAG assistant (FastAPI + FAISS + BM25 + BGE).
This file is UI only: every backend call goes through `APIClient` with per-session bearer authentication.

Layout
------
* Sidebar   : brand, new thread, recent questions, language, status
* Chat      : conversation, source cards, sticky composer
* Corpus    : upload, knowledge-base stats, document list

Styling lives in one CSS block (STYLES). Layout hooks are Streamlit `key=`
containers (`.st-key-*`) and tiny hidden marker spans, so the CSS does not
depend on Streamlit's generated class names.
"""

from html import escape
import requests
import streamlit as st

from api_client import APIClient

# --------------------------------------------------
# Page configuration
# --------------------------------------------------
st.set_page_config(
    page_title="MAIM Copilot — By A35",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="auto",  # open on desktop, collapsed on phones
)

# --------------------------------------------------
# Constants
# --------------------------------------------------
LANGUAGE_OPTIONS = ["auto", "English", "French"]
LANGUAGE_LABELS = {"auto": "Auto EN/FR", "English": "English", "French": "Français"}
MAX_UPLOAD_MB = 20
BYTES_PER_MB = 1024 * 1024

# --------------------------------------------------
# Appearance preference
# --------------------------------------------------
st.session_state.setdefault("theme", "Light")

# --------------------------------------------------
# Styles
# --------------------------------------------------
STYLES = """
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&display=swap');

/* ============ 1. Design tokens ============ */
:root {
    --a35: #F97316;
    --a35-600: #EA580C;
    --a35-700: #C2410C;
    --a35-100: #FFEDD5;
    --a35-50: #FFF7ED;
    --navy: #111827;
    --paper: #F8FAFC;
    --surface: #FFFFFF;
    --ink: #111827;
    --ink-2: #334155;
    --muted: #64748B;
    --line: #E2E8F0;
    --line-2: #CBD5E1;
    --ok-bg: #ECFDF5; --ok-line: #A7F3D0; --ok-ink: #065F46;
    --warn-bg: #FFF7ED; --warn-line: #FED7AA; --warn-ink: #9A3412;
    --bad-bg: #FEF2F2; --bad-line: #FECACA; --bad-ink: #991B1B;
    --font: 'Plus Jakarta Sans', system-ui, -apple-system, 'Segoe UI', Roboto, sans-serif;
    --shadow-1: 0 1px 2px rgba(17,24,39,.05);
    --shadow-2: 0 6px 20px rgba(17,24,39,.07);
    color-scheme: light;
}

/* ============ 2. Base ============ */
html, body, .stApp, [data-testid="stApp"], [data-testid="stAppViewContainer"], [data-testid="stMain"] {
    background: var(--paper) !important;
    color: var(--ink);
}
html, body, .stApp, .stApp button, .stApp input, .stApp textarea, .stApp p, .stApp label,
.stApp h1, .stApp h2, .stApp h3 { font-family: var(--font) !important; }
.stApp { -webkit-font-smoothing: antialiased; }
#MainMenu, footer, [data-testid="stDecoration"], [data-testid="stAppDeployButton"] { display: none !important; }
[data-testid="stHeader"] { background: transparent !important; }
[data-testid="stHeader"] * { color: var(--ink-2); }
[data-testid="stMainBlockContainer"] { max-width: 1320px; padding: 1.5rem 2rem 2rem !important; }
[data-testid="stMarkdownContainer"] { color: var(--ink); }
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p { color: var(--muted) !important; }
[data-testid="stWidgetLabel"] p { color: var(--ink-2) !important; font-weight: 600; font-size: .84rem; }
[data-testid="stSpinner"], [data-testid="stSpinner"] p { color: var(--muted) !important; }
button:focus-visible, input:focus-visible { outline: 3px solid rgba(249,115,22,.35) !important; outline-offset: 1px; }

/* Hidden layout markers (see module docstring) */
.layout-marker { display: none; }
[data-testid="stElementContainer"]:has(> [data-testid="stMarkdown"] .layout-marker),
.element-container:has(> .stMarkdown .layout-marker) { display: none !important; }

/* ============ 3. Buttons ============ */
.stButton > button {
    background: var(--surface) !important; color: var(--ink) !important;
    border: 1px solid var(--line-2) !important; border-radius: 12px !important;
    min-height: 42px; font-weight: 600; box-shadow: var(--shadow-1);
    transition: border-color .15s ease, background .15s ease, color .15s ease;
}
.stButton > button:hover { border-color: var(--a35) !important; color: var(--a35-700) !important; background: var(--a35-50) !important; }
.stButton > button [data-testid="stMarkdownContainer"], .stButton > button p,
[data-testid="stFormSubmitButton"] > button [data-testid="stMarkdownContainer"], [data-testid="stFormSubmitButton"] > button p {
    color: inherit !important; margin: 0; font-size: .88rem; font-weight: 600;
}
.stButton > button[kind="primary"], .stButton > button[data-testid="stBaseButton-primary"],
[data-testid="stFormSubmitButton"] > button {
    background: var(--a35) !important; border: 1px solid var(--a35) !important; color: #FFFFFF !important;
    border-radius: 12px !important; font-weight: 700; box-shadow: 0 4px 12px rgba(249,115,22,.25);
}
.stButton > button[kind="primary"]:hover, .stButton > button[data-testid="stBaseButton-primary"]:hover,
[data-testid="stFormSubmitButton"] > button:hover {
    background: var(--a35-600) !important; border-color: var(--a35-600) !important; color: #FFFFFF !important;
}

/* ============ 4. Inputs ============ */
[data-testid="InputInstructions"] { display: none; }
[data-testid="stSelectbox"] [data-baseweb="select"] > div {
    background: var(--surface) !important; border: 1px solid var(--line-2) !important;
    border-radius: 10px !important; min-height: 42px;
}
[data-testid="stSelectbox"] [data-baseweb="select"] * { color: var(--ink) !important; }
[data-testid="stSelectbox"] [data-baseweb="select"] div { border-color: transparent !important; background-color: transparent !important; box-shadow: none !important; }
[data-testid="stSelectbox"] [data-baseweb="select"] > div { background-color: var(--surface) !important; border: 1px solid var(--line-2) !important; }
[data-testid="stSelectbox"] [data-baseweb="select"] > div:focus-within { border-color: var(--a35) !important; box-shadow: 0 0 0 3px rgba(249,115,22,.15) !important; }
[data-testid="stSelectbox"] svg { fill: var(--muted) !important; }
[data-baseweb="popover"] > div, [data-baseweb="popover"] [data-baseweb="menu"], [data-baseweb="popover"] ul {
    background: var(--surface) !important; border-radius: 12px;
}
[data-baseweb="popover"] li, [data-baseweb="popover"] li * { color: var(--ink) !important; }
[data-baseweb="popover"] li:hover { background: var(--a35-50) !important; }
[data-baseweb="popover"] li[aria-selected="true"] { background: var(--a35-100) !important; }

[data-testid="stFileUploaderDropzone"] {
    background: var(--paper) !important; border: 1.5px dashed var(--line-2) !important;
    border-radius: 14px !important; padding: 1rem !important; transition: border-color .15s ease, background .15s ease;
}
[data-testid="stFileUploaderDropzone"]:hover { border-color: var(--a35) !important; background: var(--a35-50) !important; }
[data-testid="stFileUploaderDropzone"] * { color: var(--ink-2) !important; }
[data-testid="stFileUploaderDropzone"] small { color: var(--muted) !important; }
[data-testid="stFileUploaderDropzone"] button {
    background: var(--surface) !important; color: var(--ink) !important;
    border: 1px solid var(--line-2) !important; border-radius: 10px !important;
}
[data-testid="stFileUploaderFile"] * { color: var(--ink-2) !important; }

/* ============ 5. Alerts and expanders ============ */
[data-testid="stAlert"] { border-radius: 12px !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) { background: var(--ok-bg) !important; border: 1px solid var(--ok-line) !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentSuccess"]) * { color: var(--ok-ink) !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) { background: var(--bad-bg) !important; border: 1px solid var(--bad-line) !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentError"]) * { color: var(--bad-ink) !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) { background: var(--warn-bg) !important; border: 1px solid var(--warn-line) !important; }
[data-testid="stAlert"]:has([data-testid="stAlertContentWarning"]) * { color: var(--warn-ink) !important; }
[data-testid="stExpander"], [data-testid="stExpander"] details {
    background: var(--surface) !important; border-color: var(--line) !important; border-radius: 12px !important;
}
[data-testid="stExpander"] summary { color: var(--ink) !important; font-weight: 650; font-size: .88rem; padding: .65rem .9rem; }
[data-testid="stExpander"] summary:hover { color: var(--a35-700) !important; }
[data-testid="stExpander"] summary p, [data-testid="stExpander"] summary span { color: inherit !important; }

/* ============ 6. Sidebar ============ */
[data-testid="stSidebar"] { background: var(--surface) !important; border-right: 1px solid var(--line); }
[data-testid="stSidebar"] hr { border-color: var(--line); margin: 1rem 0; }
.brand { display: flex; align-items: center; gap: 12px; }
.brand-mark {
    flex: none; width: 40px; height: 40px; border-radius: 12px; background: var(--navy); color: var(--a35);
    display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: .9rem; letter-spacing: -.04em;
    box-shadow: inset 0 0 0 1px rgba(249,115,22,.55);
}
.brand-name { font-weight: 800; font-size: 1.05rem; color: var(--ink); line-height: 1.15; }
.brand-by { font-size: .78rem; color: var(--muted); margin-top: 2px; }
.brand-by b { color: var(--a35-600); font-weight: 700; }
.section-label { color: var(--muted); font-size: .8rem; font-weight: 700; margin: 1.3rem 0 .55rem; }
.thread-item { display: flex; align-items: center; gap: 10px; padding: 9px 10px; border-radius: 10px; color: var(--ink-2); font-size: .86rem; }
.thread-item:first-child { background: var(--paper); color: var(--ink); font-weight: 600; }
.thread-dot { flex: none; width: 6px; height: 6px; border-radius: 50%; background: var(--a35); }
.thread-text { overflow: hidden; text-overflow: ellipsis; white-space: nowrap; }
.sidebar-note { color: var(--muted); font-size: .84rem; line-height: 1.5; }
.status-chip {
    display: inline-flex; align-items: center; gap: 7px; padding: 5px 11px; border-radius: 999px;
    font-size: .76rem; font-weight: 650; border: 1px solid;
}
.status-chip::before { content: ""; width: 7px; height: 7px; border-radius: 50%; background: currentColor; }
.status-chip.ok { background: var(--ok-bg); border-color: var(--ok-line); color: var(--ok-ink); }
.status-chip.down { background: var(--bad-bg); border-color: var(--bad-line); color: var(--bad-ink); }

/* Mobile top bar (the sidebar is collapsed on phones) */
.topbar { display: none; }

/* ============ 7. Workspace layout ============ */
[data-testid="stHorizontalBlock"]:has(.workspace-marker) { align-items: flex-start; gap: 1.75rem; }

/* Inline rows that must never stack: composer, panel header, confirm/cancel */
[data-testid="stForm"] [data-testid="stHorizontalBlock"], .st-key-corpus_panel [data-testid="stHorizontalBlock"] {
    flex-wrap: nowrap !important; gap: .5rem !important; align-items: center !important;
}
[data-testid="stForm"] [data-testid="stHorizontalBlock"] > div, .st-key-corpus_panel [data-testid="stHorizontalBlock"] > div {
    min-width: 0 !important; width: auto !important; flex: 1 1 0 !important;
}
[data-testid="stForm"] [data-testid="stHorizontalBlock"] > div:has(.row-lead) + div,
.st-key-corpus_panel [data-testid="stHorizontalBlock"] > div:has(.row-lead) + div { flex: 0 0 auto !important; }

/* Allow flex/grid children to shrink so long text wraps instead of widening the layout */
[data-testid="stHorizontalBlock"] > div, .st-key-corpus_panel, .st-key-corpus_panel [data-testid="stElementContainer"],
.st-key-corpus_panel [data-testid="stMarkdown"], .st-key-corpus_panel [data-testid="stMarkdownContainer"],
.st-key-corpus_panel [data-testid="stVerticalBlock"] { min-width: 0; max-width: 100%; }

/* ============ 8. Hero / empty state ============ */
.hero { text-align: center; padding: 3rem 1rem 1.4rem; }
.hero-mark {
    width: 56px; height: 56px; margin: 0 auto 1.1rem; border-radius: 16px; background: var(--navy); color: var(--a35);
    display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 1.1rem; letter-spacing: -.04em;
    box-shadow: inset 0 0 0 1px rgba(249,115,22,.55), var(--shadow-2);
}
.hero-pill { display: inline-block; padding: 5px 13px; border-radius: 999px; background: var(--a35-100); color: var(--a35-700); font-weight: 700; font-size: .78rem; margin-bottom: .9rem; }
.hero-title { color: var(--ink) !important; font-size: 2.15rem !important; font-weight: 800; letter-spacing: -.025em; line-height: 1.15; margin: 0; padding: 0; }
.hero-subtitle { color: var(--muted) !important; margin: .7rem auto 0; max-width: 34rem; font-size: .98rem; line-height: 1.55; }
.hero-chips { display: flex; flex-wrap: wrap; justify-content: center; gap: 8px; margin-top: 1.1rem; }
.hero-chips span { padding: 5px 12px; border: 1px solid var(--line); border-radius: 999px; background: var(--surface); color: var(--ink-2); font-size: .78rem; font-weight: 600; }
.st-key-suggestions .stButton > button { min-height: 58px; justify-content: flex-start; text-align: left; padding: 0 1.1rem; border-radius: 14px !important; }
.st-key-suggestions .stButton > button p { font-size: .92rem; }
.section-head { font-weight: 800; font-size: 1.1rem; color: var(--ink); margin: .25rem 0 1rem; letter-spacing: -.01em; }

/* ============ 9. Chat ============ */
[data-testid="stChatMessage"] {
    background: var(--surface) !important; color: var(--ink) !important; border: 1px solid var(--line);
    border-radius: 18px; padding: 16px 18px; margin: 0 0 14px; gap: 14px; box-shadow: var(--shadow-1); align-items: flex-start;
}
[data-testid="stChatMessageAvatarAssistant"] { background: var(--navy) !important; color: var(--a35) !important; border-radius: 10px !important; }
[data-testid="stChatMessageAvatarAssistant"] svg { color: var(--a35) !important; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p { line-height: 1.65; font-size: .95rem; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] code { background: var(--a35-50); color: var(--a35-700); border-radius: 6px; padding: .1em .35em; }
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] li { line-height: 1.6; }
/* User bubble: navy, right aligned, no avatar */
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
    background: var(--navy) !important; border-color: var(--navy); width: fit-content; max-width: 88%; margin-left: auto;
    border-radius: 18px 18px 6px 18px; padding: 12px 18px;
}
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) [data-testid="stChatMessageAvatarUser"] { display: none; }
[data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) * { color: var(--paper) !important; }

/* Source cards */
.sources-grid { display: grid; grid-template-columns: repeat(auto-fill, minmax(230px, 1fr)); gap: 10px; }
.source-card { display: flex; gap: 10px; align-items: flex-start; background: var(--paper); border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; }
.source-id { flex: none; min-width: 32px; text-align: center; padding: 3px 7px; border-radius: 7px; background: var(--a35-100); color: var(--a35-700); font-weight: 750; font-size: .74rem; }
.source-body { min-width: 0; }
.source-title { color: var(--ink); font-weight: 650; font-size: .85rem; line-height: 1.3; overflow-wrap: anywhere; word-break: break-word; }
.source-meta { color: var(--muted); font-size: .76rem; margin-top: 2px; }
.citation-status { margin-top: 10px; padding: 9px 12px; border-radius: 10px; font-size: .82rem; font-weight: 600; border: 1px solid; }
.citation-status.ok { background: var(--ok-bg); border-color: var(--ok-line); color: var(--ok-ink); }
.citation-status.warn { background: var(--warn-bg); border-color: var(--warn-line); color: var(--warn-ink); }

/* Composer: one rounded pill, pinned to the bottom of the chat column */
[data-testid="stElementContainer"]:has([data-testid="stForm"]), .element-container:has([data-testid="stForm"]) {
    position: sticky; bottom: 0; z-index: 20; padding: 1.25rem 0 max(.75rem, env(safe-area-inset-bottom));
    background: linear-gradient(to top, var(--paper) 70%, rgba(248,250,252,0));
}
[data-testid="stForm"] {
    background: var(--surface) !important; border: 1px solid var(--line-2) !important; border-radius: 18px !important;
    padding: 8px !important; box-shadow: var(--shadow-2); transition: border-color .15s ease, box-shadow .15s ease;
}
[data-testid="stForm"]:focus-within { border-color: var(--a35) !important; box-shadow: 0 0 0 4px rgba(249,115,22,.14), var(--shadow-2); }
[data-testid="stForm"] [data-baseweb="input"], [data-testid="stForm"] [data-baseweb="base-input"] {
    background: #FFFFFF !important; border: none !important; box-shadow: none !important;
}
[data-testid="stForm"] input {
    background: #FFFFFF !important; color: var(--ink) !important; -webkit-text-fill-color: var(--ink) !important;
    caret-color: var(--a35) !important; font-size: 1rem !important; font-weight: 500; min-height: 44px; padding-left: .75rem;
}
/* Remove Streamlit's default red focus border; the pill itself shows the orange focus ring */
[data-testid="stForm"] [data-testid="stTextInput"] *, [data-testid="stForm"] [data-testid="stTextInput"] *:focus,
[data-testid="stForm"] [data-testid="stTextInput"] *:focus-within { border-color: transparent !important; box-shadow: none !important; outline: none !important; }
[data-testid="stForm"] input::placeholder { color: var(--muted) !important; -webkit-text-fill-color: var(--muted) !important; opacity: 1; }
[data-testid="stForm"] [data-testid="stFormSubmitButton"] > button { min-height: 44px; min-width: 84px; padding: 0 1.2rem; }

/* ============ 10. Corpus panel ============ */
.st-key-corpus_panel [data-testid="stFileUploader"] { margin-top: .35rem; }
.st-key-corpus_panel {
    background: var(--surface) !important; border: 1px solid var(--line) !important; border-radius: 20px !important;
    padding: 1.15rem !important; box-shadow: var(--shadow-2); gap: .9rem !important;
}
.panel-title { color: var(--ink); font-weight: 800; font-size: 1.05rem; margin-bottom: 6px; }
.stats-grid { display: grid; grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 8px; }
.stat { background: var(--paper); border: 1px solid var(--line); border-radius: 10px; padding: 10px 12px; }
.stat-value { font-size: 1.2rem; font-weight: 800; color: var(--ink); line-height: 1.2; }
.stat-label { font-size: .76rem; color: var(--muted); font-weight: 600; margin-top: 2px; }
/* Never let flex squeeze doc-card children below their content height (prevents overlapping text) */
[class*="st-key-doc_"] > [data-testid="stElementContainer"], [class*="st-key-doc_"] > div { flex-shrink: 0 !important; }
[class*="st-key-doc_"] { background: var(--paper); border: 1px solid var(--line); border-radius: 12px; padding: 10px 12px; gap: .55rem !important; min-width: 0; max-width: 100%; overflow: hidden; }
.doc-row { display: flex; align-items: center; gap: 10px; width: 100%; min-width: 0; }
.doc-icon {
    flex: none; width: 34px; height: 34px; border-radius: 9px; background: var(--a35-100); color: var(--a35-700);
    font-size: .64rem; font-weight: 800; display: flex; align-items: center; justify-content: center;
}
.doc-info { flex: 1 1 0; min-width: 0; }
.doc-name { color: var(--ink); font-size: .84rem; font-weight: 650; line-height: 1.3; overflow-wrap: anywhere; word-break: break-word; white-space: normal; }
.doc-meta { color: var(--muted); font-size: .76rem; margin-top: 2px; }
.empty-docs { color: var(--muted); font-size: .86rem; text-align: center; padding: 1.1rem .5rem; border: 1px dashed var(--line-2); border-radius: 12px; }
.confirm-box { word-break: break-word; background: var(--warn-bg); border: 1px solid var(--warn-line); color: var(--warn-ink); border-radius: 10px; padding: 9px 12px; font-size: .82rem; line-height: 1.4; overflow-wrap: anywhere; }
[class*="st-key-rm_"] .stButton > button { min-height: 32px; font-size: .78rem; color: var(--muted) !important; background: transparent !important; border-color: transparent !important; box-shadow: none; }
[class*="st-key-rm_"] .stButton > button:hover { color: var(--bad-ink) !important; background: var(--bad-bg) !important; border-color: var(--bad-line) !important; }
[class*="st-key-confirm_"] .stButton > button { background: #DC2626 !important; border-color: #DC2626 !important; box-shadow: none; }
[class*="st-key-confirm_"] .stButton > button:hover { background: #B91C1C !important; border-color: #B91C1C !important; }

/* ============ 11. Responsive ============ */
@media (max-width: 1000px) {
    /* Tablet and below: chat first, corpus panel underneath */
    [data-testid="stHorizontalBlock"]:has(.workspace-marker) { flex-wrap: wrap !important; gap: 1.25rem; }
    [data-testid="stHorizontalBlock"]:has(.workspace-marker) > div { flex: 1 1 100% !important; width: 100% !important; min-width: 100% !important; }
    .hero { padding-top: 1.75rem; }
}
@media (max-width: 900px) {
    [data-testid="stMainBlockContainer"] { padding: 1rem .9rem 1.5rem !important; }
    /* left padding keeps the brand clear of Streamlit's sidebar toggle */
    .topbar { display: flex; align-items: center; justify-content: space-between; gap: 10px; margin-bottom: .5rem; padding-left: 2.6rem; }
    .topbar .brand-mark { width: 34px; height: 34px; font-size: .8rem; border-radius: 10px; }
    .topbar .brand-by { display: none; }
}
@media (max-width: 640px) {
    .hero-title { font-size: 1.6rem !important; }
    .hero-subtitle { font-size: .9rem; }
    [data-testid="stChatMessage"] { padding: 13px 14px; gap: 10px; border-radius: 16px; }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) { max-width: 94%; padding: 11px 14px; }
    .sources-grid { grid-template-columns: 1fr; }
    .st-key-suggestions [data-testid="stHorizontalBlock"] { flex-wrap: wrap !important; }
    .st-key-suggestions [data-testid="stHorizontalBlock"] > div { flex: 1 1 100% !important; min-width: 100% !important; }
}
@media (max-width: 430px) {
    /* Phones such as 393px wide */
    [data-testid="stMainBlockContainer"] { padding: .75rem .65rem 1.25rem !important; max-width: 100vw !important; overflow-x: hidden; }
    .hero { padding: 1.1rem .25rem 1rem; }
    .hero-mark { width: 48px; height: 48px; margin-bottom: .8rem; }
    .hero-title { font-size: 1.4rem !important; overflow-wrap: anywhere; }
    .hero-chips span { font-size: .72rem; padding: 4px 10px; }
    [data-testid="stChatMessageAvatarAssistant"] { display: none; }
    [data-testid="stForm"] { padding: 6px !important; border-radius: 16px !important; }
    [data-testid="stForm"] [data-testid="stFormSubmitButton"] > button { min-width: 72px; padding: 0 .9rem; }
    .st-key-corpus_panel { padding: .9rem !important; border-radius: 16px !important; }
}
@media (prefers-reduced-motion: reduce) {
    * { transition: none !important; animation: none !important; }
}
"""

# Blank lines are stripped so Streamlit's markdown parser keeps the block intact.
DARK_THEME_STYLES = r"""
:root {
    color-scheme: dark;
    --paper:#0B1220; --surface:#111827; --ink:#F8FAFC; --ink-2:#CBD5E1;
    --muted:#94A3B8; --line:#263449; --line-2:#3A4A60;
    --a35-100:#431F0D; --a35-50:#2A190F;
    --ok-bg:#052E24; --ok-line:#065F46; --ok-ink:#6EE7B7;
    --warn-bg:#3A210D; --warn-line:#92400E; --warn-ink:#FDBA74;
    --bad-bg:#3B1118; --bad-line:#991B1B; --bad-ink:#FCA5A5;
    --shadow-1:0 1px 2px rgba(0,0,0,.22); --shadow-2:0 8px 24px rgba(0,0,0,.28);
}
html,body,.stApp,[data-testid="stApp"],[data-testid="stAppViewContainer"],
[data-testid="stMain"],[data-testid="stMainBlockContainer"] {
    background:var(--paper)!important;color:var(--ink)!important;
}
[data-testid="stSidebar"],.st-key-corpus_panel,[data-testid="stChatMessage"],
[data-testid="stExpander"],[data-testid="stExpander"] details,[data-testid="stForm"],
.stat,[class*="st-key-doc_"] {
    background:var(--surface)!important;color:var(--ink)!important;border-color:var(--line)!important;
}
.stApp p,.stApp label,.stApp h1,.stApp h2,.stApp h3,
.stApp [data-testid="stMarkdownContainer"],.stApp [data-testid="stWidgetLabel"] p,
[data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p,
[data-testid="stExpander"] summary,.section-head,.panel-title,.brand-name,.doc-name,
.source-title,.stat-value {color:var(--ink)!important;}
.stApp [data-testid="stCaptionContainer"],.stApp [data-testid="stCaptionContainer"] p,
.brand-by,.section-label,.doc-meta,.source-meta,.stat-label {color:var(--muted)!important;}
.stButton>button,[data-testid="stSelectbox"] [data-baseweb="select"]>div,
[data-testid="stForm"] input,[data-testid="stForm"] [data-baseweb="input"],
[data-testid="stForm"] [data-baseweb="base-input"],[data-testid="stFileUploaderDropzone"],
[data-testid="stFileUploaderDropzone"] button {
    background:#172235!important;color:var(--ink)!important;border-color:var(--line-2)!important;
}
.stButton>button[kind="primary"],.stButton>button[data-testid="stBaseButton-primary"],
[data-testid="stFormSubmitButton"]>button {
    background:var(--a35)!important;color:#FFFFFF!important;border-color:var(--a35)!important;
}
[data-testid="stForm"] input {color:#F8FAFC!important;-webkit-text-fill-color:#F8FAFC!important;}
[data-testid="stForm"] input::placeholder {color:#94A3B8!important;-webkit-text-fill-color:#94A3B8!important;}
[data-testid="stSelectbox"] [data-baseweb="select"] *,
[data-testid="stFileUploaderDropzone"] *,[data-testid="stFileUploaderFile"] * {color:var(--ink-2)!important;}
[data-testid="stExpander"] summary p,[data-testid="stExpander"] summary span {color:var(--ink)!important;}
.source-card,.stat,.thread-item:first-child {background:#172235!important;border-color:var(--line)!important;}
.source-id {background:#431F0D!important;color:#FDBA74!important;}
.citation-status.ok {background:var(--ok-bg)!important;border-color:var(--ok-line)!important;color:var(--ok-ink)!important;}
.citation-status.warn {background:var(--warn-bg)!important;border-color:var(--warn-line)!important;color:var(--warn-ink)!important;}
.confirm-box {background:var(--warn-bg)!important;border-color:var(--warn-line)!important;color:var(--warn-ink)!important;}
[data-testid="stHeader"] {background:transparent!important;}
"""

active_theme_styles = DARK_THEME_STYLES if st.session_state.theme == "Dark" else ""
st.markdown(
    "<style>" + "\n".join(
        line for line in (STYLES + active_theme_styles).splitlines() if line.strip()
    ) + "</style>",
    unsafe_allow_html=True,
)


# --------------------------------------------------
# Small helpers
# --------------------------------------------------
def html(markup: str) -> None:
    """Render trusted HTML. Callers must escape any dynamic text with esc()."""
    st.markdown(markup, unsafe_allow_html=True)


def esc(value) -> str:
    return escape(str(value))


def status_chip(ready: bool, ok_text: str, down_text: str) -> str:
    css, text = ("ok", ok_text) if ready else ("down", down_text)
    return f'<span class="status-chip {css}">{esc(text)}</span>'


# --------------------------------------------------
# API client and session state
# --------------------------------------------------
@st.cache_resource
def get_api_client():
    return APIClient()


api = get_api_client()

for _key, _default in {
    "messages": [],
    "language": "auto",
    "pending_delete": None,
    "uploader_nonce": 0,  # bumping it resets the file uploader after a successful upload
    "access_token": None,
    "current_user": None,
    "auth_mode": "Login",
}.items():
    st.session_state.setdefault(_key, _default)

# --------------------------------------------------
# Authentication
# --------------------------------------------------
def clear_auth_state() -> None:
    st.session_state.access_token = None
    st.session_state.current_user = None
    st.session_state.messages = []
    st.session_state.pending_delete = None


def render_auth_page() -> None:
    """Render login and open registration before exposing the workspace."""
    st.markdown(
        """
        <div class="hero" style="padding-top:2rem">
          <div class="hero-mark">A35</div>
          <div class="hero-pill">MAIM Knowledge Assistant — By A35</div>
          <h1 class="hero-title">Welcome to MAIM Copilot</h1>
          <div class="hero-subtitle">Sign in to research across your academic documents.</div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    left, center, right = st.columns([1, 1.15, 1])
    with center:
        with st.container(border=True):
            mode = st.radio(
                "Account",
                ["Login", "Register"],
                horizontal=True,
                key="auth_mode",
            )
            with st.form("authentication_form", clear_on_submit=False):
                email = st.text_input("Email", placeholder="you@example.com")
                password = st.text_input("Password", type="password", placeholder="Password")
                if mode == "Register":
                    confirm_password = st.text_input(
                        "Confirm password", type="password", placeholder="Confirm password"
                    )
                else:
                    confirm_password = None
                submitted = st.form_submit_button(
                    "Sign in" if mode == "Login" else "Create account",
                    type="primary",
                    use_container_width=True,
                )
    
            if submitted:
                if not email.strip() or not password:
                    st.error("Please enter your email and password.")
                elif mode == "Register" and password != confirm_password:
                    st.error("The passwords do not match.")
                elif mode == "Register" and len(password) < 12:
                    st.error("Password must contain at least 12 characters.")
                else:
                    try:
                        if mode == "Register":
                            api.register(email=email.strip(), password=password)
                            st.success("Account created. You can now sign in.")
                            st.session_state.auth_mode = "Login"
                            st.rerun()
                        else:
                            result = api.login(email=email.strip(), password=password)
                            st.session_state.access_token = result["access_token"]
                            st.session_state.current_user = result["user"]
                            st.session_state.messages = []
                            st.rerun()
                    except requests.exceptions.HTTPError as error:
                        detail = "Authentication request failed."
                        try:
                            detail = error.response.json().get("detail", detail)
                        except Exception:
                            pass
                        st.error(str(detail))
                    except Exception as error:
                        st.error(f"Could not connect to the authentication service: {error}")


# Validate an existing Streamlit session against the backend on each rerun.
if st.session_state.access_token:
    try:
        st.session_state.current_user = api.get_current_user(
            st.session_state.access_token
        )
    except Exception:
        clear_auth_state()
        st.warning("Your session has expired. Please sign in again.")

if not st.session_state.access_token or not st.session_state.current_user:
    render_auth_page()
    st.stop()


# --------------------------------------------------
# Backend status
# --------------------------------------------------
try:
    backend_ready = bool(api.check_health().get("pipeline_initialized"))
except Exception:
    backend_ready = False


# --------------------------------------------------
# Sidebar
# --------------------------------------------------
def render_sidebar() -> None:
    with st.sidebar:
        html(
            '<div class="brand"><div class="brand-mark">A35</div><div>'
            '<div class="brand-name">MAIM Copilot</div>'
            '<div class="brand-by">Knowledge Assistant by <b>A35</b></div>'
            "</div></div>"
        )
        st.write("")
        user = st.session_state.current_user or {}
        st.caption(f"Signed in as {user.get('email', 'User')} · {user.get('role', 'user').title()}")
        if st.button("Log out", key="logout_button", use_container_width=True):
            try:
                api.logout(st.session_state.access_token)
            except Exception:
                # Clear the local session even if the server session is already invalid.
                pass
            clear_auth_state()
            st.rerun()

        if st.button("＋  New Research Thread", type="primary", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        # Questions asked in this session (not independently stored threads).
        html('<div class="section-label">Recent threads</div>')
        user_questions = [m["content"] for m in st.session_state.messages if m["role"] == "user"]
        if user_questions:
            items = "".join(
                f'<div class="thread-item" title="{esc(question)}"><span class="thread-dot"></span>'
                f'<span class="thread-text">{esc(question)}</span></div>'
                for question in reversed(user_questions[-8:])
            )
            html(f'<div class="thread-list">{items}</div>')
        else:
            html('<div class="sidebar-note">Your research conversations will appear here.</div>')

        st.divider()
        html('<div class="section-label" style="margin-top:0">Preferences</div>')
        st.selectbox(
            "Response language",
            options=LANGUAGE_OPTIONS,
            format_func=lambda value: LANGUAGE_LABELS[value],
            key="language",
        )
        st.markdown("**Appearance**")
        appearance_light, appearance_dark = st.columns(2, gap="small")
        with appearance_light:
            if st.button(
                "☀️ Light",
                key="theme_light_button",
                use_container_width=True,
                type="primary" if st.session_state.theme == "Light" else "secondary",
            ):
                st.session_state.theme = "Light"
                st.rerun()
        with appearance_dark:
            if st.button(
                "🌙 Dark",
                key="theme_dark_button",
                use_container_width=True,
                type="primary" if st.session_state.theme == "Dark" else "secondary",
            ):
                st.session_state.theme = "Dark"
                st.rerun()
        if st.button("Clear conversation", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

        st.divider()
        html(status_chip(backend_ready, "FastAPI · RAG pipeline ready", "Backend unavailable"))


# --------------------------------------------------
# Chat
# --------------------------------------------------
def render_sources(sources, citation_validation, expanded: bool) -> None:
    if not sources:
        st.caption("No sources were returned for this answer.")
        return

    cards = "".join(
        '<div class="source-card">'
        f'<span class="source-id">{esc(source.get("id", "S?"))}</span>'
        '<div class="source-body">'
        f'<div class="source-title">{esc(source.get("source", "Unknown PDF"))}</div>'
        f'<div class="source-meta">Page {esc(source.get("page", "—"))}</div>'
        "</div></div>"
        for source in sources
    )

    if citation_validation.get("valid"):
        status = '<div class="citation-status ok">✓ Citation IDs passed backend validation.</div>'
    else:
        invalid_ids = citation_validation.get("invalid_ids", [])
        detail = f" Invalid citations: {esc(', '.join(str(i) for i in invalid_ids))}" if invalid_ids else ""
        status = f'<div class="citation-status warn">⚠ Some citation IDs could not be validated.{detail}</div>'

    with st.expander(f"Sources & citations ({len(sources)})", expanded=expanded):
        html(f'<div class="sources-grid">{cards}</div>{status}')


def render_messages(show_sources: bool = True) -> None:
    messages = st.session_state.messages
    html('<div class="section-head">Research conversation</div>')
    last_assistant = max((i for i, m in enumerate(messages) if m["role"] == "assistant"), default=None)
    for index, message in enumerate(messages):
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if show_sources and message["role"] == "assistant":
                render_sources(
                    message.get("sources", []),
                    message.get("citation_validation", {}),
                    expanded=(index == last_assistant),  # older answers stay collapsed
                )


def render_empty_state() -> None:
    html(
        '<div class="hero">'
        '<div class="hero-mark">A35</div>'
        '<div class="hero-pill">MAIM Knowledge Assistant — By A35</div>'
        '<h1 class="hero-title">What are you researching today?</h1>'
        '<div class="hero-subtitle">Ask questions across your academic PDFs and get answers with cited sources.</div>'
        '<div class="hero-chips"><span>Hybrid retrieval</span><span>Cited answers</span><span>English and Français</span></div>'
        "</div>"
    )
    with st.container(key="suggestions"):
        left, right = st.columns(2)
        with left:
            if st.button("Compare BM25 and FAISS", key="suggest_compare", use_container_width=True):
                st.session_state.queued_question = "Compare BM25 and FAISS. Explain their differences."
                st.rerun()
        with right:
            if st.button("Résumer en français", key="suggest_summary", use_container_width=True):
                st.session_state.queued_question = "Résume les documents académiques en français."
                st.rerun()


def render_chat() -> None:
    html('<span class="layout-marker workspace-marker"></span>')  # lets CSS stack the workspace on small screens
    queued_question = st.session_state.pop("queued_question", None)

    # The history slot is created BEFORE the composer, so the thinking indicator
    # renders in the conversation area above it.
    history_slot = st.container()

    with st.form("research_composer", clear_on_submit=True, border=False):
        input_col, send_col = st.columns([6, 1], vertical_alignment="center")
        with input_col:
            html('<span class="layout-marker row-lead"></span>')
            question_input = st.text_input(
                "Research question",
                placeholder="Ask your academic question...",
                label_visibility="collapsed",
            )
        with send_col:
            submitted = st.form_submit_button("Send", type="primary")

    question = None
    if submitted and question_input and question_input.strip():
        question = question_input.strip()
    elif queued_question:
        question = queued_question

    if question:
        st.session_state.messages.append({"role": "user", "content": question})
        with history_slot:
            render_messages(show_sources=False)
            with st.chat_message("assistant"):
                with st.spinner("Thinking · searching your academic documents..."):
                    try:
                        response = api.ask_question(
                            question=question,
                            language=st.session_state.language,
                            access_token=st.session_state.access_token,
                        )
                        result = response["data"]
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": result.get("answer", "No answer returned by the API."),
                            "sources": result.get("sources", []),
                            "citation_validation": result.get("citation_validation", {}),
                        })
                    except Exception as error:
                        st.session_state.messages.append({
                            "role": "assistant",
                            "content": f"An error occurred while generating the answer: {error}",
                            "sources": [],
                            "citation_validation": {},
                        })
        # Re-render the final answer in normal history order.
        st.rerun()

    with history_slot:
        if st.session_state.messages:
            render_messages()
        else:
            render_empty_state()


# --------------------------------------------------
# Corpus and upload panel
# --------------------------------------------------
def render_flash() -> None:
    """Show a message stored before a rerun (otherwise it would never be seen)."""
    flash = st.session_state.pop("flash", None)
    if flash:
        kind, message = flash
        (st.success if kind == "success" else st.error)(message)


def render_upload() -> None:
    if (st.session_state.current_user or {}).get("role") != "admin":
        return

    uploaded_file = st.file_uploader(
        "Drop PDFs or Browse",
        type=["pdf"],
        accept_multiple_files=False,
        max_upload_size=MAX_UPLOAD_MB,
        help=f"PDF only · Maximum {MAX_UPLOAD_MB} MB per file",
        key=f"pdf_uploader_{st.session_state.uploader_nonce}",
    )
    if uploaded_file is None:
        return
    if uploaded_file.size > MAX_UPLOAD_MB * BYTES_PER_MB:
        st.error(f"Maximum file size is {MAX_UPLOAD_MB} MB.")
        return
    if st.button("Upload and index PDF", type="primary", use_container_width=True):
        try:
            with st.spinner("Uploading PDF and rebuilding the knowledge index..."):
                result = api.upload_document(uploaded_file, access_token=st.session_state.access_token)
        except Exception as error:
            st.error(f"Upload or indexing failed: {error}")
            return
        index_stats = result.get("index", {})
        st.session_state.flash = (
            "success",
            f"{result.get('message', 'Document uploaded successfully.')} "
            f"Indexed {index_stats.get('documents', 0)} documents, {index_stats.get('chunks', 0)} chunks.",
        )
        st.session_state.uploader_nonce += 1
        st.rerun()


def render_document(index: int, document: dict) -> None:
    filename = document.get("filename", "Unknown PDF")
    size_mb = document.get("size_bytes", 0) / BYTES_PER_MB
    with st.container(key=f"doc_{index}"):
        html(
            '<div class="doc-row"><div class="doc-icon">PDF</div><div class="doc-info">'
            f'<div class="doc-name">{esc(filename)}</div>'
            f'<div class="doc-meta">{size_mb:.2f} MB</div>'
            "</div></div>"
        )
        if (st.session_state.current_user or {}).get("role") == "admin":
            if st.session_state.pending_delete == filename:
                html(f'<div class="confirm-box">Delete <b>{esc(filename)}</b> from the knowledge base?</div>')
                confirm_col, cancel_col = st.columns(2)
                with confirm_col:
                    if st.button("Confirm", key=f"confirm_{index}", type="primary", use_container_width=True):
                        try:
                            api.delete_document(filename, access_token=st.session_state.access_token)
                        except Exception as error:
                            st.error(f"Delete failed: {error}")
                        else:
                            st.session_state.pending_delete = None
                            st.session_state.flash = ("success", "Document deleted.")
                            st.rerun()
                with cancel_col:
                    if st.button("Cancel", key=f"cancel_{index}", use_container_width=True):
                        st.session_state.pending_delete = None
                        st.rerun()
            elif st.button("Remove document", key=f"rm_{index}", use_container_width=True):
                st.session_state.pending_delete = filename
                st.rerun()


def render_corpus() -> None:
    try:
        documents_response = api.list_documents(access_token=st.session_state.access_token)
    except Exception as error:
        st.error(f"Could not load the knowledge base: {error}")
        return

    documents = documents_response.get("documents", [])
    total_documents = documents_response.get("total", len(documents))
    indexed_documents = documents_response.get("indexed_documents", 0)
    total_chunks = documents_response.get("indexed_chunks", 0)
    storage_mb = sum(doc.get("size_bytes", 0) for doc in documents) / BYTES_PER_MB

    with st.container(key="corpus_panel"):
        head_col, refresh_col = st.columns([3, 2], vertical_alignment="center")
        with head_col:
            html('<span class="layout-marker row-lead"></span>')
            panel_title = (
                "Corpus &amp; Upload"
                if (st.session_state.current_user or {}).get("role") == "admin"
                else "Knowledge Base"
            )
            html(
                f'<div class="panel-title">{panel_title}</div>'
                + status_chip(backend_ready, "FAISS + BM25 ready", "Pipeline unavailable")
            )
        with refresh_col:
            if st.button("↻ Refresh"):
                st.rerun()

        render_flash()
        if (st.session_state.current_user or {}).get("role") == "admin":
            render_upload()
        else:
            st.caption("Read-only access · Contact an administrator to add or remove PDFs.")

        html(
            '<div class="stats-grid">'
            f'<div class="stat"><div class="stat-value">{indexed_documents}</div><div class="stat-label">Indexed</div></div>'
            f'<div class="stat"><div class="stat-value">{total_documents}</div><div class="stat-label">Total PDFs</div></div>'
            f'<div class="stat"><div class="stat-value">{total_chunks:,}</div><div class="stat-label">Chunks</div></div>'
            f'<div class="stat"><div class="stat-value">{storage_mb:.2f} MB</div><div class="stat-label">Storage used</div></div>'
            "</div>"
        )

        html('<div class="section-label" style="margin:.4rem 0 0">Indexed documents</div>')
        if not documents:
            html('<div class="empty-docs">No documents yet. Upload a PDF to build your knowledge base.</div>')
        else:
            # Long lists scroll inside the panel instead of stretching the page.
            with st.container(height=380 if len(documents) > 4 else "content", border=False):
                for index, document in enumerate(documents):
                    render_document(index, document)


# --------------------------------------------------
# Page assembly
# --------------------------------------------------
render_sidebar()

html(
    '<div class="topbar"><div class="brand"><div class="brand-mark">A35</div><div>'
    '<div class="brand-name">MAIM Copilot</div><div class="brand-by">by <b>A35</b></div>'
    "</div></div>" + status_chip(backend_ready, "Pipeline ready", "Offline") + "</div>"
)

chat_col, corpus_col = st.columns([2.55, 1], gap="large")
with chat_col:
    render_chat()
with corpus_col:
    render_corpus()