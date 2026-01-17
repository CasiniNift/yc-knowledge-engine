#!/usr/bin/env python3
"""
Extract transcripts from all Y Combinator YouTube videos.

Usage:
    python scripts/extract_transcripts.py

This script:
1. Reads video IDs from data/videos.json
2. Extracts transcripts using youtube-transcript-api
3. Falls back to yt-dlp + whisper for videos without captions
4. Saves each transcript as a JSON file in data/transcripts/
"""

import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

DATA_DIR = Path(__file__).parent.parent / "data"
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"

# Rate limiting
DELAY_BETWEEN_REQUESTS = 0.5  # seconds


def extract_with_youtube_transcript_api(video_id: str) -> Optional[list[dict]]:
    """Extract transcript using youtube-transcript-api."""
    try:
        from youtube_transcript_api import YouTubeTranscriptApi

        # Try to get transcript (prefer manual over auto-generated)
        transcript_list = YouTubeTranscriptApi.list_transcripts(video_id)

        # Try manual transcripts first
        try:
            transcript = transcript_list.find_manually_created_transcript(['en'])
            return transcript.fetch()
        except:
            pass

        # Fall back to auto-generated
        try:
            transcript = transcript_list.find_generated_transcript(['en'])
            return transcript.fetch()
        except:
            pass

        # Try any available transcript
        for transcript in transcript_list:
            if transcript.language_code.startswith('en'):
                return transcript.fetch()

        return None

    except Exception as e:
        return None


def extract_with_ytdlp(video_id: str, output_dir: Path) -> Optional[str]:
    """Extract transcript using yt-dlp subtitles download."""
    url = f"https://www.youtube.com/watch?v={video_id}"
    output_path = output_dir / f"{video_id}"

    try:
        # Try to download subtitles
        cmd = [
            "yt-dlp",
            "--skip-download",
            "--write-auto-sub",
            "--write-sub",
            "--sub-lang", "en",
            "--sub-format", "json3",
            "-o", str(output_path),
            url
        ]

        result = subprocess.run(cmd, capture_output=True, text=True, timeout=60)

        # Look for downloaded subtitle file
        for ext in [".en.json3", ".en-orig.json3"]:
            sub_file = Path(str(output_path) + ext)
            if sub_file.exists():
                with open(sub_file, "r") as f:
                    data = json.load(f)

                # Parse json3 format
                transcript = []
                for event in data.get("events", []):
                    if "segs" in event:
                        text = "".join(seg.get("utf8", "") for seg in event["segs"])
                        if text.strip():
                            transcript.append({
                                "start": event.get("tStartMs", 0) / 1000,
                                "duration": event.get("dDurationMs", 0) / 1000,
                                "text": text.strip()
                            })

                sub_file.unlink()  # Clean up
                return transcript

        return None

    except Exception as e:
        return None


def format_transcript_text(transcript: list[dict]) -> str:
    """Convert transcript segments to full text."""
    return " ".join(seg.get("text", "") for seg in transcript)


def merge_transcript_segments(transcript: list[dict], max_gap: float = 2.0) -> list[dict]:
    """Merge transcript segments that are close together."""
    if not transcript:
        return []

    merged = []
    current = transcript[0].copy()

    for seg in transcript[1:]:
        # Calculate gap between segments
        current_end = current.get("start", 0) + current.get("duration", 0)
        gap = seg.get("start", 0) - current_end

        # Merge if gap is small
        if gap < max_gap:
            current["text"] = current.get("text", "") + " " + seg.get("text", "")
            current["duration"] = seg.get("start", 0) + seg.get("duration", 0) - current.get("start", 0)
        else:
            merged.append(current)
            current = seg.copy()

    merged.append(current)
    return merged


def save_transcript(video: dict, transcript: list[dict], method: str):
    """Save transcript to JSON file."""
    video_id = video["video_id"]

    # Create transcript document
    doc = {
        "video_id": video_id,
        "title": video.get("title", ""),
        "youtube_url": video.get("youtube_url", f"https://www.youtube.com/watch?v={video_id}"),
        "publish_date": video.get("publish_date", ""),
        "duration_seconds": video.get("duration_seconds", 0),
        "duration": video.get("duration", ""),
        "channel": "Y Combinator",
        "series": video.get("series", ""),
        "description": video.get("description", ""),
        "extraction_method": method,
        "transcript": transcript,
        "full_text": format_transcript_text(transcript)
    }

    # Save to file
    output_file = TRANSCRIPTS_DIR / f"{video_id}.json"
    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(doc, f, indent=2, ensure_ascii=False)

    return output_file


def main():
    """Main function to extract all transcripts."""
    TRANSCRIPTS_DIR.mkdir(parents=True, exist_ok=True)

    # Load video list
    videos_file = DATA_DIR / "videos.json"
    if not videos_file.exists():
        print("Error: videos.json not found. Run fetch_video_list.py first.")
        sys.exit(1)

    with open(videos_file, "r") as f:
        videos = json.load(f)

    print(f"Found {len(videos)} videos to process")

    # Track statistics
    stats = {
        "success_api": 0,
        "success_ytdlp": 0,
        "failed": 0,
        "skipped": 0
    }

    failed_videos = []

    for video in tqdm(videos, desc="Extracting transcripts"):
        video_id = video["video_id"]

        # Skip if already processed
        output_file = TRANSCRIPTS_DIR / f"{video_id}.json"
        if output_file.exists():
            stats["skipped"] += 1
            continue

        # Try youtube-transcript-api first
        transcript = extract_with_youtube_transcript_api(video_id)

        if transcript:
            # Merge segments for cleaner output
            transcript = merge_transcript_segments(transcript)
            save_transcript(video, transcript, "youtube-transcript-api")
            stats["success_api"] += 1
        else:
            # Fall back to yt-dlp
            transcript = extract_with_ytdlp(video_id, TRANSCRIPTS_DIR)

            if transcript:
                transcript = merge_transcript_segments(transcript)
                save_transcript(video, transcript, "yt-dlp")
                stats["success_ytdlp"] += 1
            else:
                failed_videos.append(video)
                stats["failed"] += 1

        # Rate limiting
        time.sleep(DELAY_BETWEEN_REQUESTS)

    # Print summary
    print("\n" + "=" * 50)
    print("Extraction Complete!")
    print("=" * 50)
    print(f"  Extracted via API:    {stats['success_api']}")
    print(f"  Extracted via yt-dlp: {stats['success_ytdlp']}")
    print(f"  Skipped (existing):   {stats['skipped']}")
    print(f"  Failed:               {stats['failed']}")
    print(f"  Total:                {len(videos)}")

    # Save failed videos for retry
    if failed_videos:
        failed_file = DATA_DIR / "failed_transcripts.json"
        with open(failed_file, "w") as f:
            json.dump(failed_videos, f, indent=2)
        print(f"\nFailed videos saved to: {failed_file}")
        print("You may need to use Whisper for these videos (see scripts/transcribe_with_whisper.py)")


if __name__ == "__main__":
    main()
