# Emotion-Aware LLM Orchestration Platform

A production-style conversational AI backend that detects user emotion, scores emotional intensity, tracks conversation memory, assesses safety risk, routes to a response path, and logs request traces for monitoring.

## Architecture

```text
User Message
  -> EmotionService
  -> IntensityService
  -> MemoryService (FAISS + sentence-transformers)
  -> RiskService
  -> RouterService
  -> LLMService or Safe Template
  -> ResponseService
  -> TraceLogger (SQLite)
```

## Tech Stack

- Backend: FastAPI
- Emotion model: `j-hartmann/emotion-english-distilroberta-base`
- Memory: FAISS with `all-MiniLM-L6-v2` embeddings
- Risk layer: rule-based signals plus optional local Part B model
- LLM API: Groq
- Dashboard: Streamlit
- Persistence: SQLite trace logs and local FAISS files

## Quick Start

```bash
cd backend
pip install -r requirements.txt
cp .env.example .env
# Edit .env and set GROQ_API_KEY
uvicorn app.main:app --reload
```

The API runs at `http://localhost:8000`.

Run the dashboard:

```bash
cd dashboard
pip install -r requirements.txt
streamlit run streamlit_app.py
```

## Docker Compose

```bash
set GROQ_API_KEY=your_key_here
docker-compose up --build
```

Services:

- Backend: `http://localhost:8000`
- Dashboard: `http://localhost:8501`

## API

### `GET /health`

Returns:

```json
{"status": "ok"}
```

### `POST /analyze`

Single-message analysis without storing a conversation turn.

```json
{
  "text": "I'm feeling anxious about tomorrow",
  "conversation_id": "optional-conv-id",
  "user_id": "optional-user-id"
}
```

Returns a `SafeResponse`.

### `POST /chat`

Conversation mode with memory storage.

```json
{
  "text": "I've been worried for days now",
  "conversation_id": "conv-12345",
  "user_id": "optional-user-id"
}
```

Returns a `SafeResponse` and stores the turn in FAISS-backed memory.

### `GET /conversation/{conversation_id}/timeline`

Returns stored turns and emotional trajectory for a conversation.

### `GET /metrics/summary`

Returns aggregate trace metrics from SQLite.

## Configuration

Environment variables:

```bash
GROQ_API_KEY=your-api-key
DEBUG=false
LOG_LEVEL=INFO
DATABASE_URL=sqlite:///data/trace_logs.db
FAISS_DB_PATH=./data/faiss_db
EMOTION_MODEL_NAME=j-hartmann/emotion-english-distilroberta-base
SAFETY_MODEL_PATH=../outputs_partB_lm
SENTENCE_EMBEDDING_MODEL=sentence-transformers/all-MiniLM-L6-v2
LOW_RISK_MODEL=llama3-8b-8192
HIGH_RISK_MODEL=llama-3.1-70b-versatile
```

## Tests

```bash
cd backend
pytest tests/ -v
```

## Benchmarks

```bash
python scripts/benchmark_latency.py http://localhost:8000 20
python scripts/benchmark_routing.py http://localhost:8000
python scripts/load_test_chat.py http://localhost:8000 50 10
python scripts/evaluate_emotion_model.py
```

## Notes

- The first run downloads Hugging Face models and may take longer.
- `outputs_partB_lm/outputs_partB_lm` is retained because `RiskService` can use it as an optional local safety signal.
- Runtime files are stored under `backend/data/`.
