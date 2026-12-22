"""CARN: ask about your own position in plain Hebrew."""

from __future__ import annotations

import html
import re

import streamlit as st

import agent
from app_state import AppState, load_model_cached, model_exists, model_mtime
from ui import components as ui

_EXAMPLES = [
    "שמתי 20 אלף דולר ב-MSTR בשער 310",
    "שמתי 5,000 דולר בביטקוין בשער 90000 במינוף 2",
]


def _bubble(role: str, body: str) -> str:
    t = ui.text(body)
    t = re.sub(r"(?<![\w&])_(.+?)_(?!\w)", r"<small>\1</small>", t)
    who = "me" if role == "user" else "bot"
    label = "אתה" if role == "user" else "CARN"
    return f'<div class="cx-msg {who}"><span class="cx-sr">{html.escape(label)}</span>{t}</div>'


def render(app: AppState) -> None:
    st.html('<span class="cx-coin" role="img" aria-label="CARN"></span>')
    ui.page_header("העוזר CARN", "כמה כסף שמת, ובאיזה שער? CARN מריץ את המודל על הפוזיציה שלך.")
    ss = st.session_state
    ss.setdefault("cx_agent_chat", [{"role": "assistant", "content": agent.greeting()}])

    def get_model():
        return load_model_cached(app.data, model_mtime()) if model_exists() else None

    # answer a pending message before drawing, so both sides appear in this run
    pending = ss.pop("cx_agent_send", None)
    if pending:
        ss["cx_agent_chat"].append({"role": "user", "content": pending})
        with st.spinner("CARN מריץ את המודל…"):
            try:
                ans = agent.reply(
                    pending,
                    data=app.data,
                    get_model=get_model,
                    last_price=app.last_price,
                    live_price=app.live.price,
                )
            except Exception as e:  # noqa: BLE001
                ans = f"משהו השתבש ({type(e).__name__}). אפשר לנסות שוב."
        ss["cx_agent_chat"].append({"role": "assistant", "content": ans})
        ss["cx_agent_chat"] = ss["cx_agent_chat"][-24:]

    with ui.card("chat"):
        st.html(
            '<div class="cx-chat">'
            + "".join(_bubble(m["role"], m["content"]) for m in ss["cx_agent_chat"][-12:])
            + "</div>"
        )
        if len(ss["cx_agent_chat"]) == 1:
            for i, ex in enumerate(_EXAMPLES):
                if st.button(ex, key=f"cx_agent_ex{i}"):
                    ss["cx_agent_send"] = ex
                    st.rerun()
        with st.form("cx_agent_form", clear_on_submit=True, border=False):
            txt = st.text_input("ההודעה שלך", key="cx_agent_ta")
            sent = st.form_submit_button("שליחה", type="primary")
        if sent and (txt or "").strip():
            ss["cx_agent_send"] = txt.strip()
            st.rerun()
        ui.note(f"התשובות מגיעות מ{agent.brain_label()}. זו תחזית הסתברותית, לא ייעוץ.")
