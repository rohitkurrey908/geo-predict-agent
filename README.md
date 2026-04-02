# GeoPredict Agent

Live-style geopolitical prediction agent: **LangGraph** pipeline (supervisor + 4 nodes), **Groq** Llama 3.x (default **3.3 70B**), **PyTorch** 3-layer MLP risk head, **Chroma** + **SQLite** memory, **Grok Imagine** (via **fal.ai**) for **photo + short video**, **RSS** + **Reddit** (and NewsData / YouTube) for news collection, optional **X** posting (output only), and a **dark Flet** UI for **Windows desktop** or **Replit web**.

## Folder layout

```
geo-predict-agent/
├── main.py
├── agent/
│   ├── graph.py
│   ├── nodes.py
│   ├── tools.py
│   └── memory.py
├── nn_model/
│   ├── model.py
│   └── data.py
├── visualizer/
│   └── grok_imagine.py
├── utils/
│   ├── scheduler.py
│   └── helpers.py
├── config.py
├── .env.example
├── requirements.txt
└── README.md
```

Runtime data is created under `data/` (Chroma + SQLite).

## Step-by-step setup (VS Code / Cursor)

1. **Python 3.10+** install करें (Windows पर python.org या `winget`).
2. Repo folder खोलें: `geo-predict-agent`.
3. Virtual environment (recommended):

   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```

4. `config.py` automatically loads `.env` from the project root. Copy:

   ```powershell
   copy .env.example .env
   ```

5. `.env` में नीचे दिए गए keys भरें (अगला section देखें).
6. Run:

   ```powershell
   python main.py
   ```

## API keys — कहाँ से मिलेंगे

### Groq (LLM)

1. [https://console.groq.com](https://console.groq.com) → **API Keys** → create key.
2. `.env` में `GROQ_API_KEY=` set करें.
3. Model `GROQ_MODEL=llama-3.3-70b-versatile` (or latest from [Groq models](https://console.groq.com/docs/models); older ids like `llama-3.1-70b-versatile` are retired).

### NewsData.io

1. [https://newsdata.io](https://newsdata.io) register → **Dashboard**.
2. Copy `API Key` → `NEWSDATA_API_KEY`.

### YouTube Data API v3

1. [Google Cloud Console](https://console.cloud.google.com/) → APIs → enable **YouTube Data API v3**.
2. **Credentials** → API key → restrict (HTTP referrers / IP) as recommended.
3. `YOUTUBE_API_KEY=` set करें.

### Reddit (read-only news, free)

1. Log into Reddit → [https://www.reddit.com/prefs/apps](https://www.reddit.com/prefs/apps) → **create another app** (type **script** or personal use).
2. Note **client id** (under the app name) and **secret**.
3. `.env`: `REDDIT_CLIENT_ID`, `REDDIT_CLIENT_SECRET`, and `REDDIT_USER_AGENT` (required: e.g. `GeoPredictAgent/1.0 by /u/yourusername` per Reddit API rules).
4. Optional: `REDDIT_SUBREDDITS=worldnews+geopolitics+internationalrelations` (join with `+`, no spaces).

If Reddit vars are missing, the collector still runs using **RSS** and other sources.

### RSS (free, no API key)

- Leave `RSS_FEED_URLS` empty to use built-in feeds (BBC World + Al Jazeera all items), or set comma-separated feed URLs in `.env`.

### fal.ai (Grok Imagine — image + video)

1. [https://fal.ai](https://fal.ai) account → **API Keys**.
2. `FAL_KEY` set करें (docs में `FAL_KEY` env var).
3. Models used: `xai/grok-imagine-image`, `xai/grok-imagine-video/text-to-video` (see `visualizer/grok_imagine.py`).

### X (Twitter) posting

1. [https://developer.twitter.com](https://developer.twitter.com) → **Developer Portal** → **Projects & Apps**.
2. Create app with **read + write** permissions (posting के लिए).
3. **Keys and tokens** → Consumer Keys + **Access Token & Secret** (OAuth 1.0a user context).
4. Fill in `.env`: `X_API_KEY`, `X_API_SECRET`, `X_ACCESS_TOKEN`, `X_ACCESS_TOKEN_SECRET`.

> Note: Free tier limits apply; posting may fail if permissions or plan disallow.

## Desktop app (Windows)

```powershell
python main.py
```

Flet opens a native window. Adjust `page.window.width` / `height` in `main.py` if needed.

## Publish on Replit (web) + `flet publish`

1. New Replit → **Python** → upload/copy this project.
2. **Secrets** (locker icon) में `.env` variables add करें (same names as `.env.example`).
3. Install:

   ```bash
   pip install -r requirements.txt
   ```

4. `main.py` entry: `python main.py` (Replit will show web view).
5. For static hosting / Flet publish flow (official docs change over time):

   ```bash
   pip install flet
   flet publish main.py
   ```

   Follow CLI prompts; ensure `FAL_KEY` / `GROQ_API_KEY` **server-side** only (never expose in browser bundle). For production, prefer a **backend proxy** for fal calls if you move UI fully client-side.

## Train the neural network (MLP)

- UI: click **Train NN** (calls `train_quick()` in `nn_model/model.py`).
- Or from Python:

  ```python
  from nn_model.model import train_quick
  train_quick()
  ```

Weights save to `nn_model/risk_mlp.pt`.

## Test visual generation (Grok Imagine)

1. Set `FAL_KEY` in `.env`.
2. Run one full prediction (Continuous Mode once, or run pipeline after wiring keys).
3. Or click **Generate Visuals** after a successful run (reuses last state).

If `FAL_KEY` is missing, the UI still runs; **photo/video** steps will be skipped with warnings in `errors`.

## Architecture (short)

- **LangGraph** linear DAG: `supervisor → collector → analyst → forecaster → visualizer → reflect → persist`.
- **Collector**: NewsData.io + YouTube API + **RSS** (free) + **Reddit** hot posts (optional OAuth).
- **Analyst**: Groq + Chroma retrieval.
- **Forecaster**: MLP risk + JSON **future** scenarios (30–90 days) from Groq, each with a **rationale** linking prior SQLite forecasts + analyst notes + news; prior runs feed back into the next prediction.
- **Visualizer**: fal.ai Grok Imagine (image + video).
- **Scheduler**: `schedule` library, every **2 hours** in Continuous Mode (background thread).

## Troubleshooting

- **Chroma first run**: may download embedding models; allow network.
- **Groq**: model name must match available Groq models.
- **fal.ai**: video generation can take minutes; UI timeout is 900s for scheduled jobs.
- **Video preview**: Flet `Video` + `VideoMedia` depends on platform; fallback shows URL text.

## License

Use and modify for your own projects; ensure compliance with NewsData, YouTube, X, Groq, and fal.ai terms.
