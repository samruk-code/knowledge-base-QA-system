"""The chat page: uv run streamlit run src/kbqa/ui/app.py"""

from typing import Any

import streamlit as st

from kbqa.config import get_settings
from kbqa.ui import client as api
from kbqa.ui.render import highlight, safe_markdown

EXAMPLES = (
    "How long do I have to return an item?",
    "What is the Everyday Crew Tee made of?",
    "Do you ship to Australia?",
)
DEGRADED = {
    "fallback_model": "A backup model wrote this answer.",
    "no_generation": "No answer could be written. These are the closest passages.",
    "agent_fallback": "The step-by-step agent did not finish, so a simpler search answered.",
    "keyword_search_only": "Only keyword search was available, so results may be incomplete.",
    "unranked_results": "Sources could not be re-ranked.",
    "cost_cap": "The cost limit for one question was reached.",
}
WITHDRAWN = "The draft could not be verified against the sources, so it was replaced."


def headers() -> dict[str, str]:
    values = {}
    if key := st.session_state.get("api_key"):
        values["X-API-Key"] = key
    secret = get_settings().proxy_secret.get_secret_value()
    if secret and (address := st.context.ip_address):
        values |= {"X-Proxy-Secret": secret, "X-Client-Address": address}
    return values


def new_conversation() -> None:
    st.session_state.messages = []
    st.session_state.session_id = None


def rate(request_id: str) -> None:
    value = st.session_state[f"rating-{request_id}"]
    if value is None:
        return
    rating = "up" if value == 1 else "down"
    if not api.send_feedback(get_settings().api_url, request_id, rating, headers()):
        st.toast("Your rating could not be saved.")


def show_answer(response: dict[str, Any], withdrawn: bool) -> None:
    if withdrawn:
        st.caption(WITHDRAWN)
    if response["abstained"]:
        st.info(safe_markdown(response["answer"]), icon=":material/help:")
    else:
        st.markdown(safe_markdown(response["answer"]))
    for reason in response["degraded"]:
        st.warning(DEGRADED.get(reason, reason), icon=":material/warning:")
    if confidence := response.get("confidence"):
        st.caption(f"Confidence: {confidence}")

    if response["citations"]:
        st.caption("Sources")
    for number, citation in enumerate(response["citations"], start=1):
        updated = citation.get("last_updated")
        label = f"{number}. {citation['title']}" + (f" (updated {updated})" if updated else "")
        with st.expander(label):
            st.html(highlight(citation["chunk_text"], citation["cited_text"]))

    request_id = response["request_id"]
    st.feedback("thumbs", key=f"rating-{request_id}", on_change=rate, args=(request_id,))


def ask(question: str, mode: str) -> None:
    with st.chat_message("user"):
        st.markdown(safe_markdown(question))
    st.session_state.messages.append({"role": "user", "content": question})

    body = {"question": question, "mode": mode, "session_id": st.session_state.session_id}
    with st.chat_message("assistant"):
        status, draft = st.empty(), st.empty()
        streamed = ""
        status.caption("Sending")
        for event in api.stream_query(get_settings().api_url, body, headers()):
            if event["type"] == "status":
                status.caption(f"{event['message']}…")
            elif event["type"] == "token":
                streamed += event["text"]
                draft.markdown(safe_markdown(streamed) + " ▌")
            elif event["type"] == "reset":
                streamed = ""
                draft.empty()
            elif event["type"] == "error":
                status.empty()
                draft.empty()
                if event["status"] == 404:
                    st.session_state.session_id = None
                st.error(event["detail"])
                st.session_state.messages.append({"role": "assistant", "error": event["detail"]})
            else:
                response = event["response"]
                st.session_state.session_id = response["session_id"]
                withdrawn = bool(streamed) and not response["answer"].startswith(streamed)
                status.empty()
                with draft.container():
                    show_answer(response, withdrawn)
                st.session_state.messages.append(
                    {"role": "assistant", "response": response, "withdrawn": withdrawn}
                )


def main() -> None:
    st.set_page_config(page_title="Man's Fashion help", page_icon="👔")
    if "messages" not in st.session_state:
        new_conversation()

    with st.sidebar:
        mode = st.radio(
            "How to answer",
            ["pipeline", "agent"],
            format_func={"pipeline": "Fast", "agent": "Thorough (agent)"}.__getitem__,
        )
        st.text_input(
            "Staff access key (optional)",
            type="password",
            key="api_key",
            on_change=new_conversation,  # a conversation belongs to the key that started it
        )
        st.button("New conversation", on_click=new_conversation, width="stretch")
        st.caption(
            "A portfolio demo. The retailer and its documents are invented. "
            "Do not enter personal information."
        )

    st.title("Man's Fashion help")
    st.caption("Answers come from the store's documents, with sources.")

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if "response" in message:
                show_answer(message["response"], message["withdrawn"])
            elif "error" in message:
                st.error(message["error"])
            else:
                st.markdown(safe_markdown(message["content"]))

    example = None
    if not st.session_state.messages:
        columns = st.columns(len(EXAMPLES))
        for column, text in zip(columns, EXAMPLES, strict=True):
            if column.button(text, width="stretch"):
                example = text
    typed = st.chat_input("Ask about products, shipping or returns", max_chars=1000)
    if question := typed or example:
        ask(question, mode)


main()
