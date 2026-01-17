"""
YC Knowledge Engine - Streamlit Application

A chat interface for querying Y Combinator's startup wisdom.

Usage:
    streamlit run app.py
"""

import os
import streamlit as st
from dotenv import load_dotenv

# Load environment variables from .env for local development
load_dotenv()

# For Streamlit Cloud: load secrets into environment variables
# This ensures os.getenv() works regardless of deployment environment
try:
    if hasattr(st, "secrets"):
        for key in ["ANTHROPIC_API_KEY", "DATABASE_URL", "SUPABASE_URL", "SUPABASE_KEY"]:
            if key in st.secrets and not os.getenv(key):
                os.environ[key] = st.secrets[key]
except Exception:
    pass  # Secrets not configured yet

# Page config
st.set_page_config(
    page_title="YC Knowledge Engine",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: 700;
        color: #FF6600;
        margin-bottom: 0;
    }
    .sub-header {
        font-size: 1.1rem;
        color: #666;
        margin-bottom: 2rem;
    }
    .source-card {
        background-color: #f8f9fa;
        border-radius: 8px;
        padding: 12px;
        margin: 8px 0;
        border-left: 3px solid #FF6600;
    }
    .source-title {
        font-weight: 600;
        color: #333;
    }
    .source-meta {
        font-size: 0.85rem;
        color: #666;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 8px;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e3f2fd;
    }
    .assistant-message {
        background-color: #f5f5f5;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initialize session state variables."""
    if "messages" not in st.session_state:
        st.session_state.messages = []
    if "engine" not in st.session_state:
        st.session_state.engine = None
    if "error" not in st.session_state:
        st.session_state.error = None


def load_engine():
    """Load the RAG engine."""
    if st.session_state.engine is None:
        try:
            from src.rag_engine import RAGEngine
            st.session_state.engine = RAGEngine()
            st.session_state.error = None
        except Exception as e:
            st.session_state.error = str(e)
            return None
    return st.session_state.engine


def format_sources(sources: list[dict]) -> str:
    """Format sources as markdown."""
    if not sources:
        return ""

    lines = ["### 📹 Sources"]
    for source in sources[:5]:  # Limit to 5 sources
        title = source.get("title", "Unknown")
        url = source.get("youtube_url", "#")
        series = source.get("series", "")
        timestamp = source.get("timestamp", "")

        if timestamp:
            url = f"{url}&t={timestamp.replace(':', 'm')}s"

        series_badge = f" • {series}" if series else ""
        timestamp_badge = f" @ {timestamp}" if timestamp else ""

        lines.append(f"- [{title}]({url}){series_badge}{timestamp_badge}")

    return "\n".join(lines)


def main():
    """Main application."""
    init_session_state()

    # Header
    st.markdown('<p class="main-header">🎓 YC Knowledge Engine</p>', unsafe_allow_html=True)
    st.markdown(
        '<p class="sub-header">Ask any startup question. Get answers from 750+ Y Combinator videos.</p>',
        unsafe_allow_html=True
    )

    # Sidebar
    with st.sidebar:
        st.header("🔧 Settings")

        # Category filter
        categories = [
            "All Topics",
            "fundraising",
            "product",
            "growth",
            "sales",
            "hiring",
            "founder-mindset",
            "technical",
            "legal-finance",
            "yc-specific",
        ]

        selected_category = st.selectbox(
            "Filter by category",
            categories,
            help="Filter results to specific topics"
        )

        st.divider()

        # Stats
        st.header("📊 Knowledge Base")
        st.metric("Videos Indexed", "750+")
        st.metric("Hours of Content", "500+")

        st.divider()

        # Example questions
        st.header("💡 Try asking...")
        example_questions = [
            "What should I focus on before product-market fit?",
            "How do I know if I should pivot?",
            "What's the best way to talk to users?",
            "How should I price my SaaS product?",
            "What metrics matter for a seed-stage startup?",
        ]

        for q in example_questions:
            if st.button(q, key=f"example_{hash(q)}", use_container_width=True):
                st.session_state.pending_question = q

        st.divider()

        # Clear chat
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    # Check for errors
    if st.session_state.error:
        st.error(f"""
        **Setup Required**

        {st.session_state.error}

        Please make sure you have:
        1. Set your `ANTHROPIC_API_KEY` in `.env`
        2. Set your `DATABASE_URL` in `.env`
        3. Run the data ingestion scripts

        See the README for setup instructions.
        """)
        return

    # Load engine
    engine = load_engine()
    if engine is None and st.session_state.error:
        return

    # Display chat history
    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            st.markdown(message["content"])
            if message.get("sources"):
                with st.expander("View Sources"):
                    st.markdown(format_sources(message["sources"]))

    # Handle pending question from example buttons
    if hasattr(st.session_state, "pending_question"):
        question = st.session_state.pending_question
        del st.session_state.pending_question
    else:
        question = None

    # Chat input
    user_input = st.chat_input("Ask a startup question...")

    # Use either user input or pending question
    query = user_input or question

    if query:
        # Add user message
        st.session_state.messages.append({"role": "user", "content": query})

        with st.chat_message("user"):
            st.markdown(query)

        # Generate response
        with st.chat_message("assistant"):
            with st.spinner("Searching YC knowledge base..."):
                # Get category filter
                category_filter = None
                if selected_category != "All Topics":
                    category_filter = [selected_category]

                # Query the engine
                try:
                    result = engine.query(
                        question=query,
                        categories=category_filter,
                    )

                    answer = result["answer"]
                    sources = result["sources"]

                    st.markdown(answer)

                    if sources:
                        with st.expander("View Sources"):
                            st.markdown(format_sources(sources))

                    # Save to history
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": answer,
                        "sources": sources,
                    })

                except Exception as e:
                    error_msg = f"Sorry, I encountered an error: {str(e)}"
                    st.error(error_msg)
                    st.session_state.messages.append({
                        "role": "assistant",
                        "content": error_msg,
                    })


if __name__ == "__main__":
    main()
