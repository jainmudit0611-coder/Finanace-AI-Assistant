"""Streamlit web application for the AI Financial Support Assistant."""

import streamlit as st

from agent import run_agent

st.set_page_config(page_title="AI Financial Support Assistant")

# 1. Display the application title
st.title("AI Financial Support Assistant")

# 2. Display the application description
st.write(
    "Ask questions about debt, credit, credit reports, "
    "debt management and financial calculations."
)

# 3. Initialize chat history in Streamlit session state
if "messages" not in st.session_state:
    st.session_state.messages = []

# 4. Display previous chat messages from this session
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.write(message["content"])

# 5. Accept a new question from the user
user_question = st.chat_input(
    "Ask a question about debt, credit, or financial calculations..."
)

if user_question:
    # Show the user's question and save it in session state
    st.session_state.messages.append({"role": "user", "content": user_question})
    with st.chat_message("user"):
        st.write(user_question)

    # 6. Call the LangGraph agent and 7. Display the response
    with st.chat_message("assistant"):
        try:
            with st.spinner("Thinking..."):
                answer = run_agent(user_question)
            st.write(answer)
            # 8. Save the assistant response in session state
            st.session_state.messages.append({"role": "assistant", "content": answer})
        except Exception as error:
            error_message = f"Error: {error}"
            st.error(error_message)
            st.session_state.messages.append(
                {"role": "assistant", "content": error_message}
            )
