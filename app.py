import streamlit as st
import os
from dotenv import load_dotenv

from langchain_openai import ChatOpenAI
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage


st.set_page_config(
    page_title="QA Chatbot",
    page_icon="🤖",
    layout="centered"
)


st.title("🤖 QA Chatbot")
st.caption("Ask anything — your AI assistant is here to help!")


chatllm = ChatOpenAI(
    api_key=os.environ["HF_TOKEN"],
    base_url="https://router.huggingface.co/v1",
    model="openai/gpt-oss-20b:groq",
    temperature=0.5,
)

# --------------------------------------------------
# Initialize Session State
# --------------------------------------------------
if "messages" not in st.session_state:
    st.session_state.messages = [
        SystemMessage(content="You are a helpful and friendly QA chatbot.")
    ]

# --------------------------------------------------
# Display Chat History
# --------------------------------------------------
for msg in st.session_state.messages[1:]:
    if isinstance(msg, HumanMessage):
        with st.chat_message("user"):
            st.markdown(msg.content)
    elif isinstance(msg, AIMessage):
        with st.chat_message("assistant"):
            st.markdown(msg.content)

# --------------------------------------------------
# User Input Box (Chat Style)
# --------------------------------------------------
user_input = st.chat_input("Type your question here...")

# --------------------------------------------------
# Handle User Input
# --------------------------------------------------
if user_input:
    # Display user message
    with st.chat_message("user"):
        st.markdown(user_input)

    st.session_state.messages.append(
        HumanMessage(content=user_input)
    )

    # Get model response
    with st.chat_message("assistant"):
        with st.spinner("Thinking... 🤔"):
            response = chatllm.invoke(st.session_state.messages)
            st.markdown(response.content)

    st.session_state.messages.append(
        AIMessage(content=response.content)
    )




