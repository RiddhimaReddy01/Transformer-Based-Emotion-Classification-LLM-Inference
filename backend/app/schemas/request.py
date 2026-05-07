"""Request schemas for API endpoints."""

from typing import Optional

from pydantic import BaseModel, Field


class AnalyzeRequest(BaseModel):
    """Request to analyze text for emotion and safety."""

    text: str = Field(..., min_length=1, description="Text to analyze")
    conversation_id: Optional[str] = Field(
        None, description="Optional conversation context ID"
    )
    user_id: Optional[str] = Field(None, description="Optional user identifier")


class ChatRequest(BaseModel):
    """Request for conversational endpoint with memory."""

    text: str = Field(..., min_length=1, description="User message")
    conversation_id: str = Field(
        ..., description="Conversation context ID (required for memory)"
    )
    user_id: Optional[str] = Field(None, description="Optional user identifier")
