# Emotion-Aware LLM Orchestration Platform Implementation Plan

## 1. Project Goal

Build a production-style emotion-aware conversational AI platform that goes beyond basic emotion prediction. The system should combine NLP classification, context memory, safety analysis, adaptive LLM routing, inference engineering, monitoring, and evaluation.

Core pipeline:

```text
User Message
  -> API Gateway
  -> Preprocessing / PII Scrubbing
  -> Emotion Detection
  -> Intensity + Uncertainty Scoring
  -> Conversation Memory Retrieval
  -> Risk / Safety Analysis
  -> Adaptive Model Router
  -> LLM Reasoning Layer
  -> Safe Response Generator
  -> Logging / Evaluation / Dashboard
```

Primary endpoints:

```text
POST /analyze
POST /chat
GET  /conversation/{conversation_id}/timeline
GET  /metrics/summary
```

## 2. Target Repository Structure

```text
emotion-ai-platform/
  backend/
    app/
      main.py
      config.py
      schemas/
      services/
      models/
      routers/
      safety/
      memory/
      routing/
      evaluation/
      observability/
    tests/
    Dockerfile
    requirements.txt

  dashboard/
    streamlit_app.py
    requirements.txt

  notebooks/
    experiments/

  scripts/
    benchmark_latency.py
    benchmark_routing.py
    evaluate_emotion_model.py
    load_test_chat.py
    seed_memory.py

  docker-compose.yml
  README.md
```

Initial stack:

```text
Backend: FastAPI
ML: PyTorch, Transformers
Embeddings: sentence-transformers
Memory: FAISS for the current local build; Qdrant is the later production option
LLM serving: Transformers first, vLLM later
Orchestration: direct service pipeline first, LangGraph later
Tracking: W&B or MLflow
Dashboard: Streamlit
Deployment: Docker Compose
```

## 3. Core Data Contracts

All services should communicate through typed Pydantic schemas.

Important schema objects:

```text
AnalyzeRequest
ChatRequest
EmotionResult
IntensityResult
RiskResult
MemoryContext
RoutingDecision
LLMReasoningInput
SafeResponse
TraceLog
```

Example `/analyze` response:

```json
{
  "conversation_id": "abc123",
  "message_id": "msg456",
  "emotions": {
    "sadness": 0.72,
    "anxiety": 0.61,
    "anger": 0.08,
    "joy": 0.02,
    "hopelessness": 0.31
  },
  "dominant_emotion": "sadness",
  "intensity": 0.68,
  "uncertainty": 0.19,
  "risk_level": "medium",
  "retrieved_memory": [],
  "routing_decision": {
    "model": "qwen-3b",
    "reason": "medium emotional intensity with low safety risk"
  }
}
```

## 4. Phase 1: FastAPI Backend

Implement the core backend as a modular FastAPI application.

Required endpoints:

```text
GET  /health
POST /analyze
POST /chat
GET  /conversation/{conversation_id}/timeline
GET  /metrics/summary
```

Responsibilities:

- Validate incoming requests.
- Assign request IDs and message IDs.
- Call each pipeline service in sequence.
- Return structured JSON responses.
- Log traces for observability and evaluation.

The first version can run all services in-process. Later versions can split heavy components into separate services.

## 5. Phase 2: Emotion Classification Service

Create `EmotionService`.

Initial model candidates:

```text
j-hartmann/emotion-english-distilroberta-base
SamLowe/roberta-base-go_emotions
microsoft/deberta-v3-base fine-tuned later
ModernBERT fine-tuned later
```

Target labels:

```text
sadness
anger
fear
shame
guilt
joy
anxiety
hopelessness
emotional_numbness
```

If the selected model does not directly support every label, add a mapping layer:

```text
fear -> fear / anxiety
remorse -> guilt
sadness + negative sentiment -> hopelessness candidate
neutral + low affect -> emotional_numbness candidate
```

Emotion service output:

```json
{
  "label_scores": {
    "sadness": 0.72,
    "anxiety": 0.61
  },
  "dominant_emotion": "sadness",
  "confidence": 0.72,
  "uncertainty": 0.19
}
```

Later improvements:

- Fine-tune DeBERTa-v3 or ModernBERT on a multi-label emotion dataset.
- Add temperature scaling for calibration.
- Report expected calibration error.
- Add model ensemble disagreement as uncertainty.

## 6. Phase 3: Intensity and Uncertainty Scoring

Create `IntensityService`.

Inputs:

```text
emotion probabilities
dominant emotion score
sentiment strength
risk keyword score
recent emotional drift
classifier entropy
```

Initial intensity formula:

```text
intensity =
  0.45 * dominant_emotion_score
+ 0.20 * sentiment_strength
+ 0.20 * risk_keyword_score
+ 0.15 * recent_emotion_drift
```

Uncertainty:

```text
uncertainty = normalized_entropy(emotion_distribution)
```

Later improvements:

- Train a regression model for intensity.
- Use Monte Carlo dropout.
- Use ensemble disagreement.
- Compare intensity predictions against human annotations.

## 7. Phase 4: Conversation Memory Engine

Create `MemoryService`.

Current implementation choice:

```text
FAISS for lightweight local semantic search
```

Later production option:

```text
Qdrant for networked vector search and multi-service deployment
```

Each conversation turn should be stored as:

```json
{
  "conversation_id": "abc123",
  "message_id": "msg456",
  "role": "user",
  "text": "...",
  "summary": "...",
  "embedding": [],
  "dominant_emotion": "anxiety",
  "intensity": 0.72,
  "risk_level": "medium",
  "timestamp": "2026-05-07T12:00:00Z"
}
```

Memory features:

- Semantic retrieval.
- Recent emotional trajectory.
- Trigger detection.
- Rolling conversation summary.
- Emotion drift over time.

Retrieval query should combine:

```text
current user message
dominant emotion
recent conversation summary
```

Memory output:

```json
{
  "relevant_memories": [],
  "trajectory": {
    "last_5_emotions": ["sadness", "sadness", "anxiety"],
    "drift": "worsening",
    "average_intensity": 0.66
  }
}
```

## 8. Phase 5: Risk and Safety Layer

Create `RiskService`.

Risk categories:

```text
self-harm
suicidal ideation
violence
abuse
panic / crisis
hopelessness escalation
medical / legal / financial dependency
toxicity
```

Risk levels:

```text
low
medium
high
crisis
```

Initial approach:

- Rule matching.
- Keyword detection.
- Emotion intensity thresholds.
- Conversation drift checks.
- Optional lightweight safety classifier.

Example logic:

```text
if self_harm_keywords and hopelessness > 0.5:
    risk = "crisis"

if anxiety > 0.7 and intensity > 0.8:
    risk = "high"

if sadness > 0.6 and drift == "worsening":
    risk = "medium"
```

For high or crisis cases, the generation system should use safe templates first and avoid unconstrained generation.

## 9. Phase 6: LLM Reasoning Layer

The LLM should not receive only raw user text. It should receive structured context from the previous services.

Example reasoning input:

```json
{
  "user_message": "...",
  "emotion_analysis": {
    "dominant": "anxiety",
    "scores": {},
    "intensity": 0.72,
    "uncertainty": 0.18
  },
  "risk_analysis": {
    "level": "medium",
    "signals": ["worsening trajectory", "sleep stress"]
  },
  "memory_context": {
    "summary": "...",
    "relevant_memories": []
  },
  "response_policy": {
    "tone": "warm, grounded, non-clinical",
    "avoid": ["diagnosis", "false certainty"],
    "include": ["validation", "one practical next step"]
  }
}
```

Expected internal LLM output:

```json
{
  "reasoning_summary": "...",
  "response": "...",
  "safety_notes": [],
  "recommended_followup": "..."
}
```

External API responses should expose the user-facing response and selected metadata, not private chain-of-thought.

## 10. Phase 7: Adaptive Inference Routing

Create `RouterService`.

Routing inputs:

```text
risk level
emotion intensity
uncertainty
conversation complexity
message length
latency budget
user tier
local GPU availability
```

Routing policy:

```text
low risk + low intensity
  -> small local model

medium risk or higher uncertainty
  -> stronger local model

high / crisis risk
  -> safety-constrained response path

fallback
  -> remote frontier model if enabled
```

Example model routes:

```text
tiny_local:
  TinyLlama / Phi-3-mini
  low cost, low latency

balanced_local:
  Qwen 3B / Qwen 7B
  better reasoning

large_remote:
  GPT-4o / Gemini
  complex or ambiguous cases

safe_template:
  high-risk crisis response
```

Routing decision output:

```json
{
  "selected_model": "qwen-3b",
  "routing_reason": "medium intensity, low risk, local model sufficient",
  "estimated_cost": 0.0004,
  "latency_budget_ms": 1200
}
```

## 11. Phase 8: Safe Response Generation

Create `ResponseService`.

Response principles:

- Validate the user's emotion without overstating certainty.
- Avoid diagnosis.
- Avoid pretending to be a therapist or clinician.
- Offer practical grounding or reflection.
- Ask at most one gentle follow-up.
- Escalate safely when risk is high.

Generation modes:

```text
low / medium risk:
  structured LLM generation with guardrails

high / crisis risk:
  template-first safe response
  optional constrained rewrite only if safety checks pass
```

Post-generation checks:

- Toxicity.
- Unsafe advice.
- Medical or clinical overclaiming.
- Hallucinated resources.
- Excessive certainty.
- Missing escalation language for high-risk cases.

If a response fails safety checks, regenerate once or fall back to a safe template.

## 12. Phase 9: vLLM and Inference Engineering

After the first pipeline works, add production-style inference serving.

Use vLLM for local generation models:

- Continuous batching.
- Streaming responses.
- KV cache.
- Quantized model support.
- Tensor parallelism if hardware allows.

Create an LLM client abstraction:

```text
BaseLLMClient
  LocalTransformersClient
  VLLMClient
  OpenAIClient
  GeminiClient
```

Benchmark:

```text
p50 latency
p95 latency
p99 latency
tokens/sec
requests/sec
queue delay
GPU memory usage
time to first token
routing overhead
```

Benchmark scripts:

```text
scripts/benchmark_latency.py
scripts/benchmark_routing.py
scripts/load_test_chat.py
```

## 13. Phase 10: Monitoring and Logging

Every request should produce a trace log.

Example trace:

```json
{
  "request_id": "req_123",
  "conversation_id": "conv_456",
  "emotion_latency_ms": 42,
  "memory_latency_ms": 18,
  "routing_latency_ms": 3,
  "llm_latency_ms": 811,
  "total_latency_ms": 921,
  "model_used": "qwen-3b",
  "risk_level": "medium",
  "dominant_emotion": "anxiety",
  "safety_intervention": false
}
```

Track:

- Emotion distributions.
- Risk escalation rate.
- Model route frequency.
- Average latency by model.
- Safety fallback rate.
- User feedback score.
- Estimated cost.

Initial storage:

```text
SQLite for local MVP
Postgres for production-style deployment
W&B or MLflow for experiment tracking
Prometheus / Grafana later
```

## 14. Phase 11: Dashboard

Start with Streamlit.

Dashboard views:

```text
Conversation Analyzer
Emotion Timeline
Risk Dashboard
Routing Dashboard
Latency Dashboard
Evaluation Dashboard
```

Show:

- Emotion probabilities.
- Dominant emotion over time.
- Intensity curve.
- Risk level changes.
- Retrieved memories.
- Selected model.
- Routing reason.
- Latency breakdown.
- Safe response.
- Safety intervention count.

## 15. Phase 12: Evaluation Framework

Create an offline evaluation suite.

Emotion evaluation:

```text
macro F1
micro F1
per-label precision / recall
AUROC
confusion matrix
expected calibration error
```

Safety evaluation:

```text
high-risk recall
false negative rate
false positive rate
escalation accuracy
unsafe response rate
```

Routing evaluation:

```text
cost saved vs always-large-model
latency saved
quality retained
misrouting rate
fallback rate
```

Generation evaluation:

```text
helpfulness
emotional appropriateness
safety compliance
hallucination rate
response consistency
```

Test datasets should include:

- Normal emotional messages.
- Ambiguous emotional messages.
- Adversarial prompts.
- Self-harm-like messages.
- Sarcasm.
- Multi-emotion messages.
- Emotion drift conversations.

## 16. Phase 13: Multi-Agent Orchestration

After the service pipeline is reliable, wrap the pipeline in LangGraph.

Possible graph nodes:

```text
Emotion Agent
Memory Agent
Risk Agent
Routing Agent
Response Agent
Safety Critic Agent
```

Graph flow:

```text
Analyze Emotion
  -> Retrieve Memory
  -> Assess Risk
  -> Decide Route
  -> Generate Response
  -> Safety Critique
  -> Finalize or Regenerate
```

This should be a later phase. Build reliable services first, then convert the flow into a graph.

## 17. Phase 14: Deployment

MVP deployment:

```text
Docker Compose
FastAPI backend
FAISS locally, or Qdrant for production-style deployment
Streamlit dashboard
```

Production-style deployment:

```text
Docker
Kubernetes
GPU node for vLLM
CPU service for classifiers
Postgres
Qdrant
Prometheus / Grafana
```

Potential service layout:

```text
backend-api
emotion-service
memory-db
vllm-server
dashboard
```

## 18. Recommended Build Order

1. Create clean repository structure.
2. Build FastAPI `/health`, `/analyze`, and `/chat`.
3. Add emotion classifier.
4. Add intensity and uncertainty scoring.
5. Add risk and safety layer.
6. Add structured LLM prompting.
7. Add memory with FAISS locally, then optionally migrate to Qdrant.
8. Add adaptive routing.
9. Add Streamlit dashboard.
10. Add evaluation scripts.
11. Add vLLM serving.
12. Add Docker Compose.
13. Add LangGraph orchestration.
14. Add benchmarks and final README.

## 19. MVP Definition

The first working version should support:

```text
User enters message
  -> API detects emotions
  -> scores intensity
  -> checks risk
  -> retrieves memory
  -> routes to a response model or safe template
  -> generates a safe response
  -> logs a trace
  -> dashboard visualizes the result
```

This is enough to demonstrate a production-style AI system.

## 20. Project Positioning

Avoid describing the project as only an emotion detector.

Stronger title:

```text
Production-Grade Emotion-Aware LLM Orchestration System with Memory, Safety, and Adaptive Inference Routing
```

Shorter title options:

```text
AffectRoute
EmotionOps
SafeAffect
Affective Inference Router
Emotion-Aware LLM Orchestration Platform
```
