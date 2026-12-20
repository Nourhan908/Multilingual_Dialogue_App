
import streamlit as st

from rag.chatbot import DocumentationChatbot


# --------------------------------------------------
# Page configuration
# --------------------------------------------------

st.set_page_config(
    page_title="Multilingual Dialogue Generator",
    page_icon="💬",
    layout="wide"
)


# --------------------------------------------------
# Initialize documentation chatbot
# --------------------------------------------------

@st.cache_resource
def load_chatbot():
    return DocumentationChatbot()


chatbot = load_chatbot()


# --------------------------------------------------
# Application header
# --------------------------------------------------

st.title("💬 Multilingual Dialogue Generator")

st.markdown(
    """
    Generate multilingual dialogue using deep learning models.

    **Supported languages:** English and Spanish.
    """
)


# --------------------------------------------------
# Application tabs
# --------------------------------------------------

tab1, tab2 = st.tabs([
    "💬 Dialogue Generator",
    "📚 Application Help (RAG)"
])


# ==================================================
# TAB 1: DIALOGUE GENERATOR
# ==================================================

with tab1:

    st.header("Dialogue Generation")

    language = st.selectbox(
        "Select response language",
        ["English", "Spanish"]
    )

    model = st.selectbox(
        "Select model",
        ["GRU", "Transformer", "mT5", "Compare all models"]
    )

    context = st.text_area(
        "Enter your conversation or question",
        placeholder="Type your message here...",
        height=180
    )

    if st.button("Generate Response", type="primary"):

        if not context.strip():
            st.warning("Please enter a message first.")

        else:
            st.info(
                "Model inference will be connected after checkpoint export."
            )


# ==================================================
# TAB 2: DOCUMENTATION HELP CHATBOT
# ==================================================

with tab2:

    st.header("📚 Application Help Chatbot")

    st.write(
        """
        Ask questions about the application, its models,
        supported languages, and evaluation metrics.

        Answers are retrieved from the project documentation.
        """
    )

    question = st.text_input(
        "Ask a question",
        placeholder="How do I compare the models?"
    )

    if st.button("Ask Help Chatbot", type="primary"):

        if not question.strip():

            st.warning("Please enter a question.")

        else:

            with st.spinner("Searching the documentation..."):

                result = chatbot.ask(question)

            st.markdown("### Answer")

            st.write(result["answer"])

            if result["sources"]:

                st.markdown("### Sources")

                for index, source in enumerate(
                    result["sources"],
                    start=1
                ):

                    with st.expander(
                        f"Source {index}: {source['source']}"
                    ):

                        st.write(source["text"])

                        st.caption(
                            f"Similarity score: {source['score']:.4f}"
                        )
