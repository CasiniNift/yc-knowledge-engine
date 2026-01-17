# 🎓 YC Knowledge Engine

A RAG-powered knowledge engine that lets you query 750+ Y Combinator YouTube videos with citation-backed answers.

**Ask any startup question → Get answers from YC's best content**

## ✨ Features

- 🔍 **Semantic Search**: Find relevant advice across 750+ YC videos
- 📝 **Citation-backed Answers**: Every response cites specific videos and timestamps
- 🏷️ **Category Filtering**: Filter by topic (fundraising, product, growth, etc.)
- 💬 **Chat Interface**: Natural conversation with YC's startup wisdom
- 💰 **Low Cost**: ~$5-15/month using Claude Haiku + free embeddings

## 🚀 Quick Start

### 1. Clone and Install

```bash
cd yc-knowledge-engine
pip install -r requirements.txt
```

### 2. Set Up Environment

Copy `.env.example` to `.env` and fill in:

```bash
cp .env.example .env
```

Required API keys:
- **ANTHROPIC_API_KEY**: Get from [console.anthropic.com](https://console.anthropic.com)
- **DATABASE_URL**: Get from [Supabase](https://supabase.com) (free tier works!)

Optional:
- **YOUTUBE_API_KEY**: Get from [Google Cloud Console](https://console.cloud.google.com) (speeds up video fetching)

### 3. Set Up Database

```bash
python scripts/setup_database.py
```

### 4. Fetch and Process Videos

```bash
# Step 1: Get all YC video IDs (~750 videos)
python scripts/fetch_video_list.py

# Step 2: Extract transcripts (takes ~15-20 minutes)
python scripts/extract_transcripts.py

# Step 3: Categorize videos with AI
python scripts/categorize_videos.py

# Step 4: Chunk and embed transcripts
python scripts/chunk_transcripts.py
```

### 5. Run the App

```bash
streamlit run app.py
```

Open [http://localhost:8501](http://localhost:8501) and start asking questions!

## 📁 Project Structure

```
yc-knowledge-engine/
├── app.py                      # Streamlit chat interface
├── requirements.txt            # Python dependencies
├── .env.example                # Environment template
├── scripts/
│   ├── fetch_video_list.py     # Get all YC video IDs
│   ├── extract_transcripts.py  # Download transcripts
│   ├── categorize_videos.py    # AI-powered categorization
│   ├── chunk_transcripts.py    # Chunk + embed transcripts
│   └── setup_database.py       # Initialize database
├── src/
│   ├── database.py             # PostgreSQL/pgvector client
│   ├── embeddings.py           # Sentence-transformers embeddings
│   └── rag_engine.py           # RAG query engine
└── data/
    ├── videos.json             # Video metadata
    ├── transcripts/            # Raw transcripts (JSON)
    └── index/                  # Category indexes (MD)
```

## 🔧 Configuration

### Categories

Videos are auto-categorized into:
- `fundraising` - Pitching, investors, term sheets
- `product` - Building, PMF, user research
- `growth` - Metrics, acquisition, GTM
- `sales` - Enterprise, pricing, B2B
- `hiring` - Team, culture, management
- `founder-mindset` - Psychology, motivation
- `technical` - Engineering, AI/ML
- `legal-finance` - Incorporation, equity
- `yc-specific` - Application tips, batch stories

### Models

- **Embeddings**: `sentence-transformers/all-mpnet-base-v2` (free, local)
- **LLM**: Claude 3 Haiku (fast, ~$0.25/1M tokens)

## 💰 Cost Breakdown

| Component | Service | Cost |
|-----------|---------|------|
| Database | Supabase | Free tier |
| Embeddings | Local | Free |
| LLM | Claude Haiku | ~$5-10/mo |
| Hosting | Streamlit Cloud | Free |
| **Total** | | **$5-15/mo** |

## 🛠️ Development

### Run locally

```bash
# Install dev dependencies
pip install -r requirements.txt

# Run app in development mode
streamlit run app.py
```

### Test RAG engine

```python
from src.rag_engine import RAGEngine

engine = RAGEngine()
result = engine.query("What should I focus on before PMF?")
print(result["answer"])
```

## 📚 Data Sources

All content comes from Y Combinator's public YouTube channel:
- [Startup School](https://www.youtube.com/playlist?list=PLQ-uHSnFig5MaafmEhFox7rO-b0RxQth6)
- [Office Hours](https://www.youtube.com/c/ycombinator)
- [How to Start a Startup](https://startupclass.samaltman.com/)
- Founder interviews and more

## 🙏 Credits

- Inspired by [ChatPRD's Lenny's Podcast Transcripts](https://github.com/ChatPRD/lennys-podcast-transcripts)
- Powered by [Y Combinator](https://www.ycombinator.com/)
- Built with [Claude](https://claude.ai), [Streamlit](https://streamlit.io), and [pgvector](https://github.com/pgvector/pgvector)

## 📄 License

MIT License - Use this for learning, building, and shipping! 🚀
