"""Chat endpoint with conversation memory."""

from fastapi import APIRouter

from app.schemas import ChatRequest, SafeResponse
from app.services.pipeline_service import PipelineService

router = APIRouter(prefix="/chat", tags=["chat"])

# Global pipeline instance (shared with analyze router)
_pipeline = None


def get_pipeline() -> PipelineService:
    """Get or create pipeline service instance."""
    global _pipeline
    if _pipeline is None:
        _pipeline = PipelineService()
        _pipeline.initialize_llm()
    return _pipeline


@router.post("")
def chat(request: ChatRequest) -> SafeResponse:
    """
    Chat with the emotion-aware system, maintaining conversation memory.

    Stores turn in conversation history and uses it for context.

    Args:
        request: ChatRequest with message and conversation ID.

    Returns:
        SafeResponse with emotion-aware response and metadata.
    """
    pipeline = get_pipeline()
    response, _ = pipeline.chat(request)
    return response
