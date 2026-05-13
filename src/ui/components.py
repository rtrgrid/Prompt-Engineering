from __future__ import annotations

import streamlit as st


def app_header() -> None:
    st.title('Grid University - Synthetic Data Generation & Talk to Your Data')
    st.caption('Gemini + PostgreSQL + Streamlit + Docker + Langfuse')


def sidebar_tabs() -> str:
    st.sidebar.title('Navigation')
    return st.sidebar.radio('Choose a tab', ['Data Generation', 'Talk to your data'])


def info_card(title: str, body: str) -> None:
    with st.container(border=True):
        st.subheader(title)
        st.write(body)
