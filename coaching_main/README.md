# AI Coach Observer - Real-time Coaching Session Dashboard

A comprehensive real-time dashboard system for monitoring and analyzing coaching sessions using the GROW model. Features live audio transcription, emotion recognition, engagement tracking, and AI-powered coaching analysis.

## 🏗️ Project Structure

```
coaching_main/
├── backend/              # FastAPI backend server
│   ├── core/            # Core orchestrator
│   ├── models/          # ML models and processors
│   ├── schemas/         # Data models
│   └── main.py          # FastAPI application entry point
├── frontend/            # Streamlit dashboard  <-- the one in use
│   ├── streamlit_app.py # Entry point
│   └── ui/              # Views, split out of the single-file app
├── frontend-web/        # React dashboard (separate, not wired in yet)
├── tests/               # Regression suite + replay fixture
├── docs/known-gaps.md   # What is still blocked, and what unblocks it
├── models/              # Pre-trained ML models
│   ├── emotion_recognition/
│   ├── interest_detection/
│   ├── sarcasm_detection/
│   └── vak_inference/
├── requirements.txt     # Python dependencies
└── README.md           # This file
```

## Frontends

**Streamlit (`frontend/`) is the dashboard in use.** Run it as described below.

`frontend-web/` holds a React + Vite + TypeScript dashboard built as an
alternative. It is kept separate on purpose — nothing in the backend depends on
it, and it is not part of the normal run instructions. See
`frontend-web/README.md` if you want to try it.

### Running without API keys

The Streamlit dashboard has a **Replay sample session** button. It runs the real
analysis pipeline over a stored 40-turn transcript
(`tests/data/sample_session.json`), so you can exercise the whole system without
AssemblyAI or Gemini credentials. Everything downstream of the transcript is the
production code path.

## 🚀 Quick Start

### Prerequisites

1. **Python 3.11+** (recommended)
2. **API Keys:**
   - AssemblyAI API key (for speech-to-text)
   - Google Gemini API key (for AI analysis)
3. **System Dependencies:**
   - PyAudio requires audio system libraries
   - On Windows: Usually included with Python packages
   - On Linux: `sudo apt-get install portaudio19-dev python3-pyaudio`
   - On macOS: `brew install portaudio`

### Installation

1. **Navigate to project directory:**
   ```bash
   cd coaching_main
   ```

2. **Create virtual environment (recommended):**
   ```bash
   python -m venv venv
   
   # On Windows:
   venv\Scripts\activate
   
   # On Linux/macOS:
   source venv/bin/activate
   ```

3. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Set up environment variables:**

   Copy the template and fill it in:
   ```bash
   cp .env.example .env
   ```

   Only two values matter to start:
   ```env
   ASSEMBLYAI_API_KEY=your_assemblyai_api_key_here   # live and file modes
   GEMINI_API_KEY=your_gemini_api_key_here           # optional, prose only
   ```

   `.env.example` documents everything else — CORS origins, upload limits,
   the Gemini model id, where ChromaDB writes. Every one of them has a
   working default, so replay mode runs with no `.env` at all.
   
   Or export them in your shell:
   ```bash
   # Windows (PowerShell):
   $env:ASSEMBLYAI_API_KEY="your_key"
   $env:GEMINI_API_KEY="your_key"
   
   # Linux/macOS:
   export ASSEMBLYAI_API_KEY="your_key"
   export GEMINI_API_KEY="your_key"
   ```

## 🎯 Running the Application

The application consists of two parts that need to run simultaneously:

### 1. Backend Server (FastAPI)

Open a **first terminal** and run:

```bash
cd coaching_main

# Activate virtual environment if using one
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate

# Run the backend server
python -m backend.main

# Or using uvicorn directly:
uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
```

The backend will start on `http://localhost:8000`

**Verify it's running:**
- Visit: `http://localhost:8000/docs` (FastAPI interactive docs)
- Visit: `http://localhost:8000/health` (health check)

### 2. Frontend Dashboard (Streamlit)

Open a **second terminal** and run:

```bash
cd coaching_main

# Activate virtual environment if using one
# Windows: venv\Scripts\activate
# Linux/macOS: source venv/bin/activate

# Run Streamlit app
streamlit run frontend/streamlit_app.py

# Or if streamlit is in PATH:
streamlit run frontend/streamlit_app.py --server.port 8501
```

The dashboard will open automatically in your browser at `http://localhost:8501`

## 📋 Usage Guide

### Starting a Session

1. **Ensure both servers are running** (backend on :8000, frontend on :8501)
2. **Open the Streamlit dashboard** in your browser
3. **Check audio devices** (optional) - use the sidebar to view available microphones
4. **Click "▶️ Start Session"** in the sidebar
5. **Begin speaking** - the system will:
   - Capture audio from your microphone
   - Transcribe speech in real-time
   - Analyze emotions, engagement, and coaching quality
   - Display live feedback in the dashboard

### Monitoring the Session

The dashboard shows:
- **Real-time Transcription**: Live speech-to-text with speaker identification
- **Feedback Metrics**: Engagement scores, coaching quality, GROW phase tracking
- **Visualizations**: Charts showing emotional trajectory and engagement over time
- **Session Statistics**: Duration, chunks processed, active status

### Stopping a Session

1. Click **"⏹️ Stop Session"** in the sidebar
2. Wait for the final report to generate
3. Review the comprehensive session analysis

## 🔧 Configuration

### Audio Device Selection

If you have multiple microphones, you can select a specific device:
- The system automatically uses the default input device
- Check available devices via: `GET http://localhost:8000/devices/audio`

### Backend Configuration

All configuration is environment-driven and resolved in
`backend/config/settings.py`. Set values in `.env` rather than editing
code — see `.env.example` for the annotated list.

### Security — read before exposing this

The API has **no authentication**. It is built to run on your own machine
and the defaults assume that:

- It binds `127.0.0.1`, not `0.0.0.0`. Overriding `HOST` publishes an
  unauthenticated API to your whole network.
- CORS is an explicit allow-list (the two local dashboards), not `*`.
- The WebSocket checks `Origin` before accepting. CORS does not apply to
  WebSockets, so this is the only thing standing between a page you visit
  and a live transcript of a private coaching session.
- Uploads are extension-checked, size-capped and renamed; the client's
  filename is never used as a path.
- Replay transcripts may only be read from `TRANSCRIPT_ROOTS`.
- Model artifacts are checksummed against `models/checksums.json` before
  being unpickled. Run `python training/write_checksums.py` after any
  deliberate change to a model file.

**ChromaDB stores verbatim transcripts, unencrypted**, under
`CHROMADB_PERSIST_DIR` (default `.chromadb/`), and reports land in
`reports/` as plain JSON. Coaching sessions are sensitive. Put those
directories somewhere you are comfortable with, and use
`DELETE /session/{session_id}` to purge a session rather than deleting
files by hand.

### Retraining the models

`training/` holds one script per model, each writing into the path its
adapter already probes. Read `docs/known-gaps.md` first — three trained
models were built, measured and **rejected** because public datasets do
not transfer to coaching speech, and the scripts record what was tried:

```bash
python training/train_emotion_text.py --dry-run    # metrics, writes nothing
python training/eval_emotion_on_coaching.py        # the test that decides
python training/write_checksums.py                 # after any model change
```

Transformer checkpoints are **gitignored and reproduced**, not committed —
255 MB exceeds GitHub's per-file limit, and every script fixes its seed.
To restore the trained VAK model on a fresh clone:

```bash
python training/train_vak.py --epochs 1 --max-per-class 1200 --batch-size 32
python training/write_checksums.py
```

Without it the VAK heuristic runs, which is a working state. The metrics
JSON beside each model is committed, so measured quality stays in the
repository even where the weights do not.

## 🐛 Troubleshooting

### Common Issues

1. **"API keys not configured" error:**
   - Ensure `.env` file exists with correct keys
   - Or export environment variables before starting

2. **PyAudio installation fails:**
   - Install system audio libraries (see Prerequisites)
   - On Windows, try: `pip install pipwin` then `pipwin install pyaudio`

3. **"Cannot connect to backend" error:**
   - Verify backend is running on port 8000
   - Check firewall settings
   - Ensure no other application is using port 8000

4. **No audio captured:**
   - Check microphone permissions in system settings
   - Verify correct audio device is selected
   - Test microphone with another application

5. **AssemblyAI connection errors:**
   - Verify API key is correct and has credits
   - Check internet connection
   - Review AssemblyAI account status

### Debug Mode

Run with debug logging:
```bash
# Backend
uvicorn backend.main:app --log-level debug

# Frontend
streamlit run frontend/streamlit_app.py --logger.level=debug
```

## 📊 API Endpoints

- `GET /` - Health check
- `GET /health` - Detailed health status
- `POST /session/start` - Start a new coaching session
- `POST /session/stop` - Stop current session and get report
- `GET /session/status` - Get current session status
- `GET /devices/audio` - List available audio input devices
- `WS /ws/feedback` - WebSocket for real-time feedback

See `http://localhost:8000/docs` for interactive API documentation.

## 🏭 Production Deployment

For production deployment:

1. **Use production ASGI server:**
   ```bash
   uvicorn backend.main:app --host 0.0.0.0 --port 8000 --workers 4
   ```

2. **Configure CORS properly:**
   - Edit `backend/main.py` to specify allowed origins

3. **Set secure environment variables:**
   - Use environment variable management (AWS Secrets, etc.)
   - Never commit API keys to version control

4. **Use reverse proxy:**
   - Set up Nginx/Apache in front of the FastAPI server
   - Configure SSL/TLS certificates

## 📝 Notes

- The system uses AssemblyAI's streaming.v3 API for real-time transcription
- Models are loaded on first use - initial startup may take a moment
- ChromaDB is used for session storage (data persists in `.chromadb/` directory)
- All ML models are stored in the `models/` directory

## 🤝 Support

For issues or questions:
1. Review logs in the terminal output
2. Verify API keys and internet connectivity

   QUICK RUN
   # Terminal 1
   .\venv\Scripts\Activate.ps1
   python -m uvicorn backend.main:app --host 0.0.0.0 --port 8000 --reload
   
   # Terminal 2
   .\venv\Scripts\Activate.ps1
   streamlit run frontend/streamlit_app.py
---


---

**Happy Coaching! 🎯**
