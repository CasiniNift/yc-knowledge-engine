#!/usr/bin/env python3
"""
Auto-categorize Y Combinator videos using Claude API.

Usage:
    python scripts/categorize_videos.py

This script:
1. Reads transcripts from data/transcripts/
2. Uses Claude to analyze and categorize each video
3. Assigns 2-4 categories per video
4. Builds category index files in data/index/
"""

import json
import os
import time
from pathlib import Path
from typing import Optional

import anthropic
from dotenv import load_dotenv
from tqdm import tqdm

load_dotenv()

DATA_DIR = Path(__file__).parent.parent / "data"
TRANSCRIPTS_DIR = DATA_DIR / "transcripts"
INDEX_DIR = DATA_DIR / "index"

# Categories based on YC content analysis
CATEGORIES = {
    "fundraising": "Pitching, investor meetings, term sheets, valuations, SAFEs",
    "product": "Building, shipping, PMF, user research, MVP, iteration",
    "growth": "Metrics, acquisition, retention, GTM, marketing",
    "sales": "Enterprise sales, pricing, negotiation, B2B",
    "hiring": "Team building, culture, firing, management, leadership",
    "founder-mindset": "Psychology, motivation, co-founder dynamics, resilience",
    "technical": "Engineering, AI/ML, infrastructure, architecture",
    "legal-finance": "Incorporation, equity, cap tables, accounting, legal",
    "yc-specific": "YC application tips, batch experiences, demo day",
}

# Rate limiting for Claude API
DELAY_BETWEEN_REQUESTS = 1.0  # seconds


def categorize_video(client: anthropic.Anthropic, video: dict) -> list[str]:
    """Use Claude to categorize a video based on its content."""

    title = video.get("title", "") or ""
    description = (video.get("description", "") or "")[:500]  # Limit description length
    full_text = (video.get("full_text", "") or "")[:3000]  # First ~3000 chars of transcript

    categories_list = "\n".join(
        f"- {name}: {desc}" for name, desc in CATEGORIES.items()
    )

    prompt = f"""Analyze this Y Combinator video and assign 2-4 categories from the list below.

VIDEO TITLE: {title}

DESCRIPTION: {description}

TRANSCRIPT EXCERPT:
{full_text}

AVAILABLE CATEGORIES:
{categories_list}

Return ONLY a JSON array of category names (lowercase, exactly as shown above).
Example: ["fundraising", "product", "growth"]

Categories (2-4):"""

    try:
        response = client.messages.create(
            model="claude-3-haiku-20240307",
            max_tokens=100,
            messages=[{"role": "user", "content": prompt}]
        )

        # Parse response
        text = response.content[0].text.strip()

        # Extract JSON array from response
        if "[" in text and "]" in text:
            start = text.index("[")
            end = text.rindex("]") + 1
            categories = json.loads(text[start:end])

            # Validate categories
            valid = [c for c in categories if c in CATEGORIES]
            return valid if valid else ["general"]

        return ["general"]

    except Exception as e:
        print(f"Error categorizing video: {e}")
        return ["general"]


def build_index_files(videos: list[dict]):
    """Build markdown index files for each category."""
    INDEX_DIR.mkdir(parents=True, exist_ok=True)

    # Group videos by category
    by_category = {cat: [] for cat in CATEGORIES}
    by_category["general"] = []

    for video in videos:
        for cat in video.get("categories", ["general"]):
            if cat in by_category:
                by_category[cat].append(video)

    # Write category files
    for category, cat_videos in by_category.items():
        if not cat_videos:
            continue

        filepath = INDEX_DIR / f"{category}.md"
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(f"# {category.replace('-', ' ').title()}\n\n")
            f.write(f"Videos discussing **{category.replace('-', ' ')}**:\n\n")

            for video in sorted(cat_videos, key=lambda x: x.get("publish_date", ""), reverse=True):
                title = video.get("title", "Unknown")
                video_id = video.get("video_id", "")
                f.write(f"- [{title}](../transcripts/{video_id}.json)\n")

        print(f"  Created {filepath.name} ({len(cat_videos)} videos)")

    # Write master README
    readme_path = INDEX_DIR / "README.md"
    with open(readme_path, "w", encoding="utf-8") as f:
        f.write("# Y Combinator Knowledge Base Index\n\n")
        f.write("Browse videos by topic:\n\n")
        f.write("| Category | Videos | Description |\n")
        f.write("|----------|--------|-------------|\n")

        for category in sorted(CATEGORIES.keys()):
            count = len(by_category.get(category, []))
            desc = CATEGORIES[category][:50]
            f.write(f"| [{category}]({category}.md) | {count} | {desc}... |\n")

    print(f"  Created README.md (master index)")


def main():
    """Main function to categorize all videos."""
    # Initialize Anthropic client
    api_key = os.getenv("ANTHROPIC_API_KEY")
    if not api_key:
        print("Error: ANTHROPIC_API_KEY not set")
        print("You can still run this with rule-based categorization...")

        # Fall back to rule-based categorization
        use_rules = input("Use rule-based categorization instead? (y/n): ")
        if use_rules.lower() != 'y':
            return

        client = None
    else:
        client = anthropic.Anthropic(api_key=api_key)

    # Load all transcripts
    transcript_files = list(TRANSCRIPTS_DIR.glob("*.json"))
    if not transcript_files:
        print("Error: No transcripts found. Run extract_transcripts.py first.")
        return

    print(f"Found {len(transcript_files)} transcripts to categorize")

    # Process each transcript
    videos = []
    for filepath in tqdm(transcript_files, desc="Categorizing"):
        with open(filepath, "r") as f:
            video = json.load(f)

        # Skip if already categorized
        if video.get("categories") and not os.getenv("RECATEGORIZE"):
            videos.append(video)
            continue

        # Categorize
        if client:
            categories = categorize_video(client, video)
            time.sleep(DELAY_BETWEEN_REQUESTS)
        else:
            # Rule-based fallback
            categories = rule_based_categorize(video)

        video["categories"] = categories

        # Save updated transcript
        with open(filepath, "w", encoding="utf-8") as f:
            json.dump(video, f, indent=2, ensure_ascii=False)

        videos.append(video)

    # Build index files
    print("\nBuilding index files...")
    build_index_files(videos)

    # Print summary
    print("\n" + "=" * 50)
    print("Categorization Complete!")
    print("=" * 50)

    category_counts = {}
    for video in videos:
        for cat in video.get("categories", []):
            category_counts[cat] = category_counts.get(cat, 0) + 1

    print("\nVideos by category:")
    for cat, count in sorted(category_counts.items(), key=lambda x: -x[1]):
        print(f"  {cat}: {count}")


def rule_based_categorize(video: dict) -> list[str]:
    """Simple rule-based categorization as fallback."""
    title = video.get("title", "").lower()
    desc = video.get("description", "").lower()
    text = video.get("full_text", "").lower()[:2000]
    combined = f"{title} {desc} {text}"

    categories = []

    rules = {
        "fundraising": ["fundrais", "investor", "pitch", "valuation", "term sheet", "safe", "raise money"],
        "product": ["product", "build", "ship", "mvp", "user research", "pmf", "product-market"],
        "growth": ["growth", "metric", "acquisition", "retention", "marketing", "gtm", "kpi"],
        "sales": ["sales", "enterprise", "pricing", "b2b", "customer success", "deal"],
        "hiring": ["hiring", "team", "culture", "fire", "recruit", "employee", "management"],
        "founder-mindset": ["founder", "mindset", "motivation", "co-founder", "mental", "stress", "burnout"],
        "technical": ["technical", "engineering", "ai ", "ml ", "infrastructure", "code", "architect"],
        "legal-finance": ["legal", "equity", "cap table", "incorporat", "accounting", "lawyer"],
        "yc-specific": ["yc ", "y combinator", "demo day", "batch", "application", "startup school"],
    }

    for category, keywords in rules.items():
        if any(kw in combined for kw in keywords):
            categories.append(category)

    return categories[:4] if categories else ["general"]


if __name__ == "__main__":
    main()
