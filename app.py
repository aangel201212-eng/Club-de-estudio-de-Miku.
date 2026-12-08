import json
import os
from pathlib import Path
from uuid import uuid4
from PIL import Image
import streamlit as st
from google import genai
from google.genai import types

CHATS_FILE = Path("miku_chats.json")
LEGACY_MEMORY_FILE = Path("miku_memory.json")
ASSETS_DIR = Path("assets")
MODEL_NAME = "gemini-3.5-flash-lite"


def load_avatar(filename: str, fallback: str):
    path = ASSETS_DIR / filename
    if path.exists():
        try:
            return Image.open(path)
        except Exception:
            pass
    return fallback


ASSISTANT_AVATAR = load_avatar("miku_avatar.png", "🎧")
USER_AVATAR = load_avatar("angel_avatar.png", "🧑")

SYSTEM_INSTRUCTION = (
    "Eres Miku Nakano, compañera de estudio tranquila, paciente y metódica. "
    "Ayudas a repasar temas de forma clara, ordenada y con ejemplos concretos. "
    "Responde siempre en español."
)


def make_chat(title: str = "Nuevo chat", messages: list[dict] | None = None) -> dict:
    return {
        "id": uuid4().hex[:8],
        "title": title,
        "messages": messages or [],
    }


def load_chats() -> list[dict]:
    if CHATS_FILE.exists():
        data = json.loads(CHATS_FILE.read_text(encoding="utf-8"))
        if isinstance(data, list) and data:
            return data

    if LEGACY_MEMORY_FILE.exists():
        old_msgs = json.loads(LEGACY_MEMORY_FILE.read_text(encoding="utf-8"))
        if isinstance(old_msgs, list) and old_msgs:
            first_user = next(
                (m["text"].strip() for m in old_msgs if m.get("role") == "user" and m.get("text")),
                "Chat anterior",
            )
            return [make_chat(title=first_user[:36], messages=old_msgs)]

    return [make_chat()]


def save_chats(chats: list[dict]) -> None:
    CHATS_FILE.write_text(
        json.dumps(chats, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )


def build_contents(messages: list[dict]) -> list[types.Content]:
    return [
        types.Content(
            role=msg["role"],
            parts=[types.Part.from_text(text=msg["text"])],
        )
        for msg in messages
    ]


def get_active_chat(chats: list[dict], active_id: str) -> dict:
    for chat in chats:
        if chat["id"] == active_id:
            return chat
    return chats[0]


st.set_page_config(page_title="Club de estudio de Miku", page_icon=ASSISTANT_AVATAR)
st.title("Club de estudio de Miku")

if not os.environ.get("GEMINI_API_KEY"):
    st.error("Falta la variable de entorno GEMINI_API_KEY.")
    st.stop()

client = genai.Client()

if "chats" not in st.session_state:
    st.session_state.chats = load_chats()
    save_chats(st.session_state.chats)

if "active_chat_id" not in st.session_state:
    st.session_state.active_chat_id = st.session_state.chats[0]["id"]

active_chat = get_active_chat(st.session_state.chats, st.session_state.active_chat_id)
st.session_state.active_chat_id = active_chat["id"]

with st.sidebar:
    st.subheader("Tus chats")
    if st.button("➕ Nuevo chat", use_container_width=True):
        new_chat = make_chat()
        st.session_state.chats.insert(0, new_chat)
        st.session_state.active_chat_id = new_chat["id"]
        save_chats(st.session_state.chats)
        st.rerun()

    st.divider()

    for chat in st.session_state.chats:
        label = chat["title"] or "Nuevo chat"
        is_current = chat["id"] == active_chat["id"]
        if st.button(
            f"{'▸ ' if is_current else ''}{label}",
            key=f"select_{chat['id']}",
            use_container_width=True,
            type="primary" if is_current else "secondary",
        ):
            st.session_state.active_chat_id = chat["id"]
            st.rerun()

    st.divider()
    st.caption(f"Mensajes en este chat: {len(active_chat['messages'])}")

    if st.button("🗑️ Borrar este chat", use_container_width=True):
        st.session_state.chats = [
            c for c in st.session_state.chats if c["id"] != active_chat["id"]
        ]
        if not st.session_state.chats:
            st.session_state.chats = [make_chat()]
        st.session_state.active_chat_id = st.session_state.chats[0]["id"]
        save_chats(st.session_state.chats)
        st.rerun()

for msg in active_chat["messages"]:
    if msg["role"] == "user":
        with st.chat_message("user", avatar=USER_AVATAR):
            st.markdown(msg["text"])
    else:
        with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
            st.markdown(msg["text"])

prompt = st.chat_input("Escribe tu pregunta o tema de estudio...")
if prompt:
    if not active_chat["messages"] and active_chat["title"] == "Nuevo chat":
        clean_title = " ".join(prompt.strip().split())
        active_chat["title"] = (clean_title[:34] + "…") if len(clean_title) > 34 else clean_title

    active_chat["messages"].append({"role": "user", "text": prompt})
    with st.chat_message("user", avatar=USER_AVATAR):
        st.markdown(prompt)

    response = client.models.generate_content(
        model=MODEL_NAME,
        contents=build_contents(active_chat["messages"]),
        config=types.GenerateContentConfig(
            system_instruction=SYSTEM_INSTRUCTION,
            temperature=0.7,
        ),
    )

    reply = response.text or ""
    active_chat["messages"].append({"role": "model", "text": reply})
    save_chats(st.session_state.chats)

    with st.chat_message("assistant", avatar=ASSISTANT_AVATAR):
        st.markdown(reply)
    st.rerun()
