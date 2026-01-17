"""
RAG Engine for Y Combinator Knowledge Base.

Handles query processing, retrieval, and answer generation with citations.
"""

import os
from typing import Optional

import anthropic
from dotenv import load_dotenv

from .database import get_database
from .embeddings import embed_text

load_dotenv()


class RAGEngine:
    """
    RAG (Retrieval Augmented Generation) engine.

    Retrieves relevant transcript chunks and generates answers using Claude.
    """

    def __init__(
        self,
        model: str = "claude-3-haiku-20240307",
        top_k: int = 8,
    ):
        """
        Initialize the RAG engine.

        Args:
            model: Claude model to use (haiku is fast and cheap)
            top_k: Number of chunks to retrieve
        """
        self.model = model
        self.top_k = top_k
        self.db = get_database()

        # Initialize Anthropic client
        api_key = os.getenv("ANTHROPIC_API_KEY")
        if not api_key:
            raise ValueError("ANTHROPIC_API_KEY not set")
        self.client = anthropic.Anthropic(api_key=api_key)

    def query(
        self,
        question: str,
        categories: Optional[list[str]] = None,
        include_sources: bool = True,
    ) -> dict:
        """
        Process a user query and generate an answer.

        Args:
            question: User's question
            categories: Optional category filter (e.g., ["fundraising", "product"])
            include_sources: Whether to include source references

        Returns:
            Dict with 'answer', 'sources', and 'chunks'
        """
        # Step 1: Embed the query
        query_embedding = embed_text(question)

        # Step 2: Retrieve relevant chunks
        session = self.db.get_session()
        try:
            chunks = self.db.search_similar(
                session=session,
                query_embedding=query_embedding,
                top_k=self.top_k,
                categories=categories,
            )
        finally:
            session.close()

        if not chunks:
            return {
                "answer": "I couldn't find any relevant information in the Y Combinator knowledge base for your question.",
                "sources": [],
                "chunks": [],
            }

        # Step 3: Build context with citations
        context = self._format_context(chunks)

        # Step 4: Generate answer with Claude
        answer = self._generate_answer(question, context)

        # Step 5: Extract unique sources
        sources = self._extract_sources(chunks)

        return {
            "answer": answer,
            "sources": sources,
            "chunks": chunks,
        }

    def _format_context(self, chunks: list[dict]) -> str:
        """Format retrieved chunks as context for the LLM."""
        context_parts = []

        for i, chunk in enumerate(chunks, 1):
            title = chunk.get("title", "Unknown Video")
            timestamp = self._format_timestamp(chunk.get("start_time"))
            series = chunk.get("series", "")
            text = chunk.get("text", "")

            # Build citation reference
            if timestamp:
                citation = f"[{title} @ {timestamp}]"
            else:
                citation = f"[{title}]"

            context_parts.append(f"SOURCE {i}: {citation}\n{text}\n")

        return "\n".join(context_parts)

    def _format_timestamp(self, seconds: Optional[float]) -> str:
        """Convert seconds to MM:SS format."""
        if seconds is None:
            return ""

        seconds = int(seconds)
        minutes = seconds // 60
        secs = seconds % 60
        return f"{minutes}:{secs:02d}"

    def _generate_answer(self, question: str, context: str) -> str:
        """Generate an answer using Claude."""
        system_prompt = """You are a helpful Y Combinator startup advisor. Your knowledge comes from Y Combinator's video library, including Startup School lectures, Office Hours, and founder interviews.

INSTRUCTIONS:
1. Answer the user's question based ONLY on the provided context
2. Always cite your sources using the format [Video Title @ MM:SS]
3. If the context doesn't contain enough information, say so
4. Be concise but thorough
5. Use bullet points for lists when appropriate
6. Maintain a helpful, encouraging tone typical of YC advisors

If you cannot answer the question from the provided context, say: "I don't have specific information about this in the YC knowledge base. Here's what I found that might be related..."
"""

        user_prompt = f"""CONTEXT FROM YC VIDEOS:
{context}

USER QUESTION: {question}

Please provide a helpful answer based on the context above, citing specific videos when referencing information."""

        try:
            response = self.client.messages.create(
                model=self.model,
                max_tokens=1024,
                system=system_prompt,
                messages=[{"role": "user", "content": user_prompt}],
            )
            return response.content[0].text
        except Exception as e:
            return f"Error generating answer: {e}"

    def _extract_sources(self, chunks: list[dict]) -> list[dict]:
        """Extract unique video sources from chunks."""
        seen = set()
        sources = []

        for chunk in chunks:
            video_id = chunk.get("video_id")
            if video_id in seen:
                continue

            seen.add(video_id)
            sources.append({
                "video_id": video_id,
                "title": chunk.get("title"),
                "youtube_url": chunk.get("youtube_url"),
                "series": chunk.get("series"),
                "timestamp": self._format_timestamp(chunk.get("start_time")),
            })

        return sources

    def get_categories(self) -> list[str]:
        """Get available categories for filtering."""
        return [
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


# Convenience function
_engine = None


def get_engine() -> RAGEngine:
    """Get or create the RAG engine instance."""
    global _engine
    if _engine is None:
        _engine = RAGEngine()
    return _engine
