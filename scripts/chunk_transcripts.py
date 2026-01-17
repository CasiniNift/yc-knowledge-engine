#!/usr/bin/env python3
"""
Chunk transcripts into smaller segments for embedding.

Usage:
    python scripts/chunk_transcripts.py

This script:
1. Reads transcripts from data/transcripts/
2. Chunks them using speaker-aware semantic chunking
3. Generates embeddings using sentence-transformers
4. Stores chunks and embeddings in PostgreSQL + pgvector
"""

import json
import sys
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from tqdm import tqdm

# Add parent to path for imports
sys.path.insert(0, str(__file__).rsplit("/", 2)[0])

from src.database import Database, get_database
from src.embeddings import embed_texts

load_dotenv()

DATA_DIR = Path(__file__).parent.parent / "data"
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"

# Chunking parameters
TARGET_CHUNK_SIZE = 400  # Target tokens per chunk
MAX_CHUNK_SIZE = 600  # Maximum tokens per chunk
OVERLAP_SIZE = 50  # Overlap tokens between chunks


def estimate_tokens(text: str) -> int:
    """Rough estimate of token count (words * 1.3)."""
    return int(len(text.split()) * 1.3)


def chunk_transcript(transcript: list[dict], video_data: dict) -> list[dict]:
    """
    Chunk a transcript into smaller segments.

    Strategy:
    1. Try to preserve speaker turns
    2. Merge small segments together
    3. Split large segments at sentence boundaries
    """
    if not transcript:
        # If no timestamped segments, chunk the full text
        full_text = video_data.get("full_text", "")
        if not full_text:
            return []
        return chunk_text(full_text, video_data)

    chunks = []
    current_chunk = {
        "text": "",
        "start_time": None,
        "end_time": None,
        "speaker": None,
    }

    for segment in transcript:
        segment_text = segment.get("text", "").strip()
        if not segment_text:
            continue

        segment_start = segment.get("start", 0)
        segment_duration = segment.get("duration", 0)
        segment_end = segment_start + segment_duration

        # Initialize chunk if empty
        if not current_chunk["text"]:
            current_chunk["text"] = segment_text
            current_chunk["start_time"] = segment_start
            current_chunk["end_time"] = segment_end
            continue

        # Check if adding this segment would exceed max size
        combined_text = current_chunk["text"] + " " + segment_text
        combined_tokens = estimate_tokens(combined_text)

        if combined_tokens <= MAX_CHUNK_SIZE:
            # Add to current chunk
            current_chunk["text"] = combined_text
            current_chunk["end_time"] = segment_end
        else:
            # Save current chunk and start new one
            if estimate_tokens(current_chunk["text"]) >= 50:  # Min chunk size
                chunks.append(current_chunk.copy())

            # Start new chunk with overlap
            overlap_text = get_overlap_text(current_chunk["text"], OVERLAP_SIZE)
            current_chunk = {
                "text": overlap_text + " " + segment_text if overlap_text else segment_text,
                "start_time": segment_start,
                "end_time": segment_end,
                "speaker": None,
            }

    # Don't forget last chunk
    if current_chunk["text"] and estimate_tokens(current_chunk["text"]) >= 50:
        chunks.append(current_chunk)

    return chunks


def chunk_text(text: str, video_data: dict) -> list[dict]:
    """Chunk plain text without timestamps."""
    sentences = split_into_sentences(text)

    chunks = []
    current_chunk = {"text": "", "start_time": None, "end_time": None, "speaker": None}

    for sentence in sentences:
        if not sentence.strip():
            continue

        combined = (current_chunk["text"] + " " + sentence).strip()
        if estimate_tokens(combined) <= MAX_CHUNK_SIZE:
            current_chunk["text"] = combined
        else:
            if estimate_tokens(current_chunk["text"]) >= 50:
                chunks.append(current_chunk.copy())

            overlap_text = get_overlap_text(current_chunk["text"], OVERLAP_SIZE)
            current_chunk = {
                "text": (overlap_text + " " + sentence).strip() if overlap_text else sentence,
                "start_time": None,
                "end_time": None,
                "speaker": None,
            }

    if current_chunk["text"] and estimate_tokens(current_chunk["text"]) >= 50:
        chunks.append(current_chunk)

    return chunks


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences."""
    import re

    # Simple sentence splitting
    sentences = re.split(r"(?<=[.!?])\s+", text)
    return [s.strip() for s in sentences if s.strip()]


def get_overlap_text(text: str, target_tokens: int) -> str:
    """Get the last N tokens of text for overlap."""
    words = text.split()
    target_words = int(target_tokens / 1.3)  # Convert tokens to words
    if len(words) <= target_words:
        return text
    return " ".join(words[-target_words:])


def format_timestamp(seconds: Optional[float]) -> str:
    """Convert seconds to MM:SS or HH:MM:SS format."""
    if seconds is None:
        return ""

    seconds = int(seconds)
    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60

    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def main():
    """Main function to chunk and embed all transcripts."""
    # Initialize database
    db = get_database()

    # Load transcripts
    transcript_files = list(TRANSCRIPTS_DIR.glob("*.json"))
    if not transcript_files:
        print("Error: No transcripts found. Run extract_transcripts.py first.")
        return

    print(f"Found {len(transcript_files)} transcripts to process")

    # Process each transcript
    all_chunks = []  # Collect all chunks for batch embedding
    chunk_metadata = []  # Track metadata for each chunk

    for filepath in tqdm(transcript_files, desc="Chunking"):
        with open(filepath, "r") as f:
            video_data = json.load(f)

        video_id = video_data.get("video_id")
        transcript = video_data.get("transcript", [])

        # Chunk the transcript
        chunks = chunk_transcript(transcript, video_data)

        for i, chunk in enumerate(chunks):
            all_chunks.append(chunk["text"])
            chunk_metadata.append({
                "video_id": video_id,
                "chunk_index": i,
                "text": chunk["text"],
                "speaker": chunk.get("speaker"),
                "start_time": chunk.get("start_time"),
                "end_time": chunk.get("end_time"),
                "video_data": video_data,
            })

    print(f"\nTotal chunks: {len(all_chunks)}")

    # Generate embeddings in batches
    print("Generating embeddings (this may take a few minutes)...")
    embeddings = embed_texts(all_chunks, batch_size=64)

    # Store in database
    print("Storing in database...")
    session = db.get_session()

    try:
        # Track processed videos
        processed_videos = set()

        for metadata, embedding in tqdm(
            zip(chunk_metadata, embeddings), total=len(chunk_metadata), desc="Storing"
        ):
            video_id = metadata["video_id"]

            # Insert video if not already done
            if video_id not in processed_videos:
                video_data = metadata["video_data"]
                db.insert_video(session, video_data)
                processed_videos.add(video_id)

            # Insert chunk
            db.insert_chunk(
                session=session,
                video_id=video_id,
                chunk_index=metadata["chunk_index"],
                text=metadata["text"],
                embedding=embedding,
                speaker=metadata.get("speaker"),
                start_time=metadata.get("start_time"),
                end_time=metadata.get("end_time"),
            )

        session.commit()

        # Print summary
        video_count = db.get_video_count(session)
        chunk_count = db.get_chunk_count(session)

        print("\n" + "=" * 50)
        print("Chunking and Embedding Complete!")
        print("=" * 50)
        print(f"  Videos processed: {video_count}")
        print(f"  Chunks created: {chunk_count}")
        print(f"  Average chunks/video: {chunk_count / max(video_count, 1):.1f}")

    except Exception as e:
        session.rollback()
        print(f"Error: {e}")
        raise
    finally:
        session.close()


if __name__ == "__main__":
    main()
