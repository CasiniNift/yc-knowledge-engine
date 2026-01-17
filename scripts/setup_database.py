#!/usr/bin/env python3
"""
Set up the PostgreSQL database with pgvector.

Usage:
    python scripts/setup_database.py

This script:
1. Creates the pgvector extension
2. Creates videos and chunks tables
3. Creates HNSW index for fast similarity search

Before running:
1. Create a Supabase project at https://supabase.com
2. Get your DATABASE_URL from Project Settings > Database
3. Add it to your .env file
"""

import os
import sys

from dotenv import load_dotenv

# Add parent to path for imports
sys.path.insert(0, str(__file__).rsplit("/", 2)[0])

from src.database import Database

load_dotenv()


def main():
    """Set up the database."""
    database_url = os.getenv("DATABASE_URL")

    if not database_url:
        print("Error: DATABASE_URL not set")
        print("\nTo set up Supabase:")
        print("1. Go to https://supabase.com and create a free project")
        print("2. Go to Project Settings > Database > Connection string")
        print("3. Copy the URI and add it to your .env file:")
        print("   DATABASE_URL=postgresql://postgres:...@db.xxx.supabase.co:5432/postgres")
        return

    print("Setting up database...")
    print(f"  URL: {database_url[:50]}...")

    try:
        db = Database(database_url)
        db.create_tables()

        # Verify setup
        with db.get_session() as session:
            video_count = db.get_video_count(session)
            chunk_count = db.get_chunk_count(session)

        print("\n✓ Database setup complete!")
        print(f"  Videos: {video_count}")
        print(f"  Chunks: {chunk_count}")

    except Exception as e:
        print(f"\nError setting up database: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure your DATABASE_URL is correct")
        print("2. Check that your Supabase project allows connections")
        print("3. Ensure pgvector is enabled in your Supabase project")


if __name__ == "__main__":
    main()
