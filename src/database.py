"""
Database module for PostgreSQL + pgvector.

Handles connection, schema creation, and vector operations.
"""

import os
from typing import Optional

from dotenv import load_dotenv
from pgvector.sqlalchemy import Vector
from sqlalchemy import (
    ARRAY,
    Column,
    Date,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
    create_engine,
    text,
)
from sqlalchemy.orm import Session, declarative_base, relationship, sessionmaker

load_dotenv()

Base = declarative_base()

# Embedding dimension for sentence-transformers all-mpnet-base-v2
EMBEDDING_DIM = 768


class Video(Base):
    """Video metadata table."""

    __tablename__ = "videos"

    id = Column(String, primary_key=True)  # YouTube video ID
    title = Column(Text)
    youtube_url = Column(Text)
    publish_date = Column(Date, nullable=True)
    duration_seconds = Column(Integer, nullable=True)
    series = Column(String, nullable=True)
    speakers = Column(ARRAY(String), nullable=True)
    categories = Column(ARRAY(String), nullable=True)
    description = Column(Text, nullable=True)
    full_transcript = Column(Text, nullable=True)

    # Relationship to chunks
    chunks = relationship("Chunk", back_populates="video", cascade="all, delete-orphan")


class Chunk(Base):
    """Transcript chunk with embedding."""

    __tablename__ = "chunks"

    id = Column(Integer, primary_key=True, autoincrement=True)
    video_id = Column(String, ForeignKey("videos.id", ondelete="CASCADE"))
    chunk_index = Column(Integer)  # Position in transcript
    text = Column(Text)
    speaker = Column(String, nullable=True)
    start_time = Column(Float, nullable=True)  # Start time in seconds
    end_time = Column(Float, nullable=True)  # End time in seconds
    embedding = Column(Vector(EMBEDDING_DIM))

    # Relationship to video
    video = relationship("Video", back_populates="chunks")


class Database:
    """Database connection and operations."""

    def __init__(self, database_url: Optional[str] = None):
        """Initialize database connection."""
        self.database_url = database_url or os.getenv("DATABASE_URL")
        if not self.database_url:
            raise ValueError("DATABASE_URL not set")

        self.engine = create_engine(self.database_url)
        self.SessionLocal = sessionmaker(bind=self.engine)

    def create_tables(self):
        """Create all tables and extensions."""
        with self.engine.connect() as conn:
            # Enable pgvector extension
            conn.execute(text("CREATE EXTENSION IF NOT EXISTS vector"))
            conn.commit()

        # Create tables
        Base.metadata.create_all(self.engine)

        # Create HNSW index for fast similarity search
        with self.engine.connect() as conn:
            conn.execute(text("""
                CREATE INDEX IF NOT EXISTS chunks_embedding_idx
                ON chunks
                USING hnsw (embedding vector_cosine_ops)
            """))
            conn.commit()

        print("Database tables and indexes created successfully")

    def get_session(self) -> Session:
        """Get a new database session."""
        return self.SessionLocal()

    def insert_video(self, session: Session, video_data: dict) -> Video:
        """Insert or update a video."""
        video = session.query(Video).get(video_data["video_id"])

        # Convert empty string publish_date to None (PostgreSQL requires valid date or NULL)
        publish_date = video_data.get("publish_date")
        if publish_date == "":
            publish_date = None

        if video:
            # Update existing
            for key, value in video_data.items():
                if key != "video_id" and hasattr(video, key):
                    if key == "publish_date" and value == "":
                        value = None
                    setattr(video, key, value)
        else:
            # Insert new
            video = Video(
                id=video_data["video_id"],
                title=video_data.get("title"),
                youtube_url=video_data.get("youtube_url"),
                publish_date=publish_date,
                duration_seconds=video_data.get("duration_seconds"),
                series=video_data.get("series"),
                speakers=video_data.get("speakers"),
                categories=video_data.get("categories"),
                description=video_data.get("description"),
                full_transcript=video_data.get("full_text"),
            )
            session.add(video)

        return video

    def insert_chunk(
        self,
        session: Session,
        video_id: str,
        chunk_index: int,
        text: str,
        embedding: list[float],
        speaker: Optional[str] = None,
        start_time: Optional[float] = None,
        end_time: Optional[float] = None,
    ) -> Chunk:
        """Insert a transcript chunk with embedding."""
        chunk = Chunk(
            video_id=video_id,
            chunk_index=chunk_index,
            text=text,
            speaker=speaker,
            start_time=start_time,
            end_time=end_time,
            embedding=embedding,
        )
        session.add(chunk)
        return chunk

    def search_similar(
        self,
        session: Session,
        query_embedding: list[float],
        top_k: int = 5,
        categories: Optional[list[str]] = None,
    ) -> list[dict]:
        """
        Search for similar chunks using cosine similarity.

        Args:
            session: Database session
            query_embedding: Query vector
            top_k: Number of results to return
            categories: Optional category filter

        Returns:
            List of matching chunks with metadata
        """
        # Format embedding as PostgreSQL vector literal
        embedding_str = "[" + ",".join(str(x) for x in query_embedding) + "]"

        # Build query with or without category filter
        if categories:
            query = text("""
                SELECT
                    c.id,
                    c.video_id,
                    c.chunk_index,
                    c.text,
                    c.speaker,
                    c.start_time,
                    c.end_time,
                    v.title,
                    v.youtube_url,
                    v.series,
                    v.categories,
                    1 - (c.embedding <=> cast(:query_embedding as vector)) as similarity
                FROM chunks c
                JOIN videos v ON c.video_id = v.id
                WHERE v.categories && cast(:categories as varchar[])
                ORDER BY c.embedding <=> cast(:query_embedding as vector)
                LIMIT :top_k
            """)
            results = session.execute(
                query,
                {
                    "query_embedding": embedding_str,
                    "categories": categories,
                    "top_k": top_k,
                },
            ).fetchall()
        else:
            query = text("""
                SELECT
                    c.id,
                    c.video_id,
                    c.chunk_index,
                    c.text,
                    c.speaker,
                    c.start_time,
                    c.end_time,
                    v.title,
                    v.youtube_url,
                    v.series,
                    v.categories,
                    1 - (c.embedding <=> cast(:query_embedding as vector)) as similarity
                FROM chunks c
                JOIN videos v ON c.video_id = v.id
                ORDER BY c.embedding <=> cast(:query_embedding as vector)
                LIMIT :top_k
            """)
            results = session.execute(
                query,
                {
                    "query_embedding": embedding_str,
                    "top_k": top_k,
                },
            ).fetchall()

        return [
            {
                "chunk_id": r.id,
                "video_id": r.video_id,
                "chunk_index": r.chunk_index,
                "text": r.text,
                "speaker": r.speaker,
                "start_time": r.start_time,
                "end_time": r.end_time,
                "title": r.title,
                "youtube_url": r.youtube_url,
                "series": r.series,
                "categories": r.categories,
                "similarity": r.similarity,
            }
            for r in results
        ]

    def get_video_count(self, session: Session) -> int:
        """Get total number of videos."""
        return session.query(Video).count()

    def get_chunk_count(self, session: Session) -> int:
        """Get total number of chunks."""
        return session.query(Chunk).count()

    def delete_video_chunks(self, session: Session, video_id: str):
        """Delete all chunks for a video (for re-indexing)."""
        session.query(Chunk).filter(Chunk.video_id == video_id).delete()


# Convenience function for getting database instance
_db_instance = None


def get_database() -> Database:
    """Get or create database instance."""
    global _db_instance
    if _db_instance is None:
        _db_instance = Database()
    return _db_instance
