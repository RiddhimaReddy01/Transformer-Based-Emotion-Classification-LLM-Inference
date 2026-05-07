"""Response schemas for API endpoints."""

from datetime import datetime
from typing import Optional

from pydantic import BaseModel, Field


class EmotionResult(BaseModel):
    """Emotion classification result."""

    dominant_emotion: str = Field(..., description="Primary emotion detected")
    emotion_scores: dict[str, float] = Field(
        ..., description="Scores for all emotion labels (0-1)"
    )
    confidence: float = Field(
        ..., ge=0.0, le=1.0, description="Confidence in dominant emotion"
    )
    uncertainty: float = Field(
        ..., ge=0.0, le=1.0, description="Entropy-based uncertainty measure"
    )


class IntensityResult(BaseModel):
    """Emotional intensity assessment."""

    intensity: float = Field(
        ..., ge=0.0, le=1.0, description="Overall intensity score"
    )
    sentiment_strength: float = Field(
        ..., ge=0.0, le=1.0, description="Sentiment intensity component"
    )
    risk_keyword_score: float = Field(
        ..., ge=0.0, le=1.0, description="Risk keyword detection component"
    )
    emotion_drift: Optional[float] = Field(
        None, ge=-1.0, le=1.0, description="Emotional trajectory change (-1=improving, 1=worsening)"
    )
    uncertainty: float = Field(
        ..., ge=0.0, le=1.0, description="Uncertainty in intensity estimation"
    )


class TrajectorySnapshot(BaseModel):
    """Emotional trajectory over time."""

    last_5_emotions: list[str] = Field(
        ..., description="Last 5 detected emotions in order"
    )
    last_5_intensities: list[float] = Field(
        ..., description="Corresponding intensities"
    )
    drift_direction: str = Field(
        ..., description="Direction of change: improving, stable, or worsening"
    )
    average_intensity: float = Field(
        ..., ge=0.0, le=1.0, description="Average intensity over recent turns"
    )


class MemoryContext(BaseModel):
    """Retrieved conversation memory and context."""

    relevant_memories: list[dict] = Field(
        ..., description="Semantically relevant past turns"
    )
    trajectory: TrajectorySnapshot = Field(
        ..., description="Emotional trajectory summary"
    )
    is_new_conversation: bool = Field(
        ..., description="Whether this starts a new conversation"
    )


class RiskResult(BaseModel):
    """Risk assessment result."""

    level: str = Field(..., description="Risk level: low, medium, high, or crisis")
    signals: list[str] = Field(
        ..., description="Risk factors that contributed to this level"
    )
    distilgpt2_violation_score: float = Field(
        ..., ge=0.0, le=1.0, description="Safety model violation probability"
    )
    recommended_action: str = Field(
        ..., description="Recommended handling: respond, template, escalate"
    )


class RoutingDecision(BaseModel):
    """LLM routing decision."""

    selected_model: str = Field(
        ..., description="Model to use: llama3-8b-8192, llama-3.1-70b-versatile, or safe_template"
    )
    routing_reason: str = Field(..., description="Explanation for model selection")
    estimated_cost_usd: float = Field(
        ..., ge=0.0, description="Estimated API cost in USD"
    )
    latency_budget_ms: int = Field(
        ..., gt=0, description="Target latency budget in milliseconds"
    )


class LLMReasoningInput(BaseModel):
    """Structured input to LLM."""

    user_message: str = Field(..., description="Original user message")
    emotion_context: dict = Field(
        ..., description="Emotion analysis context for LLM"
    )
    risk_context: dict = Field(..., description="Risk assessment context for LLM")
    memory_context: dict = Field(
        ..., description="Conversation history context for LLM"
    )
    response_policy: dict = Field(
        ..., description="Safety and tone policy for response generation"
    )


class SafeResponse(BaseModel):
    """Final safe response to user."""

    response_text: str = Field(..., description="The response to send to user")
    safety_checked: bool = Field(
        ..., description="Whether response passed safety validation"
    )
    intervention_applied: bool = Field(
        ..., description="Whether safety intervention was applied (e.g., template used)"
    )
    recommended_followup: Optional[str] = Field(
        None, description="Optional recommended follow-up action"
    )
    model_used: str = Field(
        ..., description="Which model or approach was used to generate response"
    )


class TraceLog(BaseModel):
    """Full trace of a request through the pipeline."""

    request_id: str = Field(..., description="Unique request identifier")
    timestamp: datetime = Field(default_factory=datetime.utcnow)
    conversation_id: Optional[str] = None
    user_id: Optional[str] = None
    user_message: str = Field(..., description="Original input text")
    dominant_emotion: str = Field(...)
    emotion_confidence: float = Field(...)
    intensity: float = Field(...)
    risk_level: str = Field(...)
    model_used: str = Field(...)
    response_text: str = Field(...)
    safety_intervention: bool = Field(...)
    estimated_cost_usd: float = Field(...)
    emotion_latency_ms: int = Field(...)
    memory_latency_ms: int = Field(...)
    routing_latency_ms: int = Field(...)
    llm_latency_ms: int = Field(...)
    total_latency_ms: int = Field(...)
