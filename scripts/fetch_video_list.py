#!/usr/bin/env python3
"""
Fetch all video metadata from Y Combinator's YouTube channel.

Usage:
    python scripts/fetch_video_list.py

Requires:
    - YOUTUBE_API_KEY environment variable
    - Or: Run without API key to use yt-dlp (slower but no key needed)
"""

import json
import os
import subprocess
from datetime import datetime
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

# Y Combinator's YouTube channel ID
YC_CHANNEL_ID = os.getenv("YC_CHANNEL_ID", "UCcefcZRL2oaA_uBNeo5UOWg")
YC_CHANNEL_URL = f"https://www.youtube.com/channel/{YC_CHANNEL_ID}"

DATA_DIR = Path(__file__).parent.parent / "data"


def fetch_with_youtube_api() -> list[dict]:
    """Fetch videos using YouTube Data API v3 (requires API key)."""
    from googleapiclient.discovery import build

    api_key = os.getenv("YOUTUBE_API_KEY")
    if not api_key:
        raise ValueError("YOUTUBE_API_KEY not set")

    youtube = build("youtube", "v3", developerKey=api_key)

    videos = []
    next_page_token = None

    print("Fetching videos from YouTube Data API...")

    # First, get the uploads playlist ID
    channel_response = youtube.channels().list(
        part="contentDetails",
        id=YC_CHANNEL_ID
    ).execute()

    uploads_playlist_id = channel_response["items"][0]["contentDetails"]["relatedPlaylists"]["uploads"]

    # Fetch all videos from uploads playlist
    while True:
        playlist_response = youtube.playlistItems().list(
            part="snippet,contentDetails",
            playlistId=uploads_playlist_id,
            maxResults=50,
            pageToken=next_page_token
        ).execute()

        for item in playlist_response["items"]:
            snippet = item["snippet"]
            video_id = snippet["resourceId"]["videoId"]

            videos.append({
                "video_id": video_id,
                "title": snippet["title"],
                "description": snippet.get("description", ""),
                "publish_date": snippet["publishedAt"][:10],  # YYYY-MM-DD
                "youtube_url": f"https://www.youtube.com/watch?v={video_id}",
                "channel": "Y Combinator",
                "thumbnail": snippet.get("thumbnails", {}).get("high", {}).get("url", "")
            })

        next_page_token = playlist_response.get("nextPageToken")
        print(f"  Fetched {len(videos)} videos...")

        if not next_page_token:
            break

    return videos


def fetch_with_ytdlp() -> list[dict]:
    """Fetch videos using yt-dlp (no API key needed, but slower)."""
    print("Fetching videos using yt-dlp (this may take a few minutes)...")

    # Use yt-dlp to get video list
    cmd = [
        "yt-dlp",
        "--flat-playlist",
        "--dump-json",
        "--no-warnings",
        f"{YC_CHANNEL_URL}/videos"
    ]

    result = subprocess.run(cmd, capture_output=True, text=True)

    if result.returncode != 0:
        print(f"yt-dlp error: {result.stderr}")
        raise RuntimeError("Failed to fetch videos with yt-dlp")

    videos = []
    for line in result.stdout.strip().split("\n"):
        if not line:
            continue
        try:
            data = json.loads(line)
            videos.append({
                "video_id": data["id"],
                "title": data.get("title", ""),
                "description": data.get("description", ""),
                "publish_date": "",  # yt-dlp flat playlist doesn't include this
                "youtube_url": data.get("url", f"https://www.youtube.com/watch?v={data['id']}"),
                "channel": "Y Combinator",
                "duration_seconds": data.get("duration"),
            })
        except json.JSONDecodeError:
            continue

    print(f"  Found {len(videos)} videos")
    return videos


def enrich_video_metadata(videos: list[dict]) -> list[dict]:
    """Add additional metadata like duration using yt-dlp."""
    print("Enriching video metadata...")

    enriched = []
    for video in tqdm(videos, desc="Enriching"):
        if video.get("duration_seconds"):
            enriched.append(video)
            continue

        try:
            cmd = [
                "yt-dlp",
                "--dump-json",
                "--no-download",
                "--no-warnings",
                video["youtube_url"]
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)

            if result.returncode == 0:
                data = json.loads(result.stdout)
                video["duration_seconds"] = data.get("duration", 0)
                video["duration"] = format_duration(data.get("duration", 0))
                video["view_count"] = data.get("view_count", 0)
                if not video.get("publish_date"):
                    upload_date = data.get("upload_date", "")
                    if upload_date:
                        video["publish_date"] = f"{upload_date[:4]}-{upload_date[4:6]}-{upload_date[6:8]}"
        except Exception as e:
            print(f"  Warning: Could not enrich {video['video_id']}: {e}")

        enriched.append(video)

    return enriched


def format_duration(seconds: int) -> str:
    """Convert seconds to HH:MM:SS or MM:SS format."""
    if not seconds:
        return "0:00"

    hours = seconds // 3600
    minutes = (seconds % 3600) // 60
    secs = seconds % 60

    if hours > 0:
        return f"{hours}:{minutes:02d}:{secs:02d}"
    return f"{minutes}:{secs:02d}"


def detect_series(title: str, description: str) -> str:
    """Detect which YC series the video belongs to."""
    title_lower = title.lower() if title else ""
    desc_lower = description.lower() if description else ""

    series_patterns = {
        "Startup School": ["startup school", "sschool"],
        "Office Hours": ["office hours"],
        "How to Start a Startup": ["how to start a startup", "sam altman's startup class"],
        "Lightcone Podcast": ["lightcone"],
        "Design Review": ["design review"],
        "Demo Day": ["demo day"],
        "Founder Stories": ["founder", "interview"],
    }

    for series, patterns in series_patterns.items():
        for pattern in patterns:
            if pattern in title_lower or pattern in desc_lower:
                return series

    return "General"


def main():
    """Main function to fetch and save video list."""
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # Try YouTube API first, fall back to yt-dlp
    try:
        if os.getenv("YOUTUBE_API_KEY"):
            videos = fetch_with_youtube_api()
        else:
            print("No YOUTUBE_API_KEY found, using yt-dlp...")
            videos = fetch_with_ytdlp()
    except Exception as e:
        print(f"YouTube API failed: {e}")
        print("Falling back to yt-dlp...")
        videos = fetch_with_ytdlp()

    # Enrich with additional metadata
    videos = enrich_video_metadata(videos)

    # Detect series for each video
    for video in videos:
        video["series"] = detect_series(video["title"], video.get("description", ""))

    # Sort by publish date (newest first)
    videos.sort(key=lambda x: x.get("publish_date", ""), reverse=True)

    # Save to JSON
    output_file = DATA_DIR / "videos.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(videos, f, indent=2, ensure_ascii=False)

    print(f"\n✓ Saved {len(videos)} videos to {output_file}")

    # Print summary
    series_counts = {}
    for video in videos:
        series = video.get("series", "Unknown")
        series_counts[series] = series_counts.get(series, 0) + 1

    print("\nVideos by series:")
    for series, count in sorted(series_counts.items(), key=lambda x: -x[1]):
        print(f"  {series}: {count}")


if __name__ == "__main__":
    main()
