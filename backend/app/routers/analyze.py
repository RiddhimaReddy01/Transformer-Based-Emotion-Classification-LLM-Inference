"""Analyze endpoint for single message emotion analysis."""

from fastapi import APIRouter

from app.schemas import AnalyzeRequest, SafeResponse
from app.services.pipeline_service import PipelineService

router = APIRouter(prefix="/analyze", tags=["analyze"])

# Global pipeline instance
_pipeline = None


def get_pipeline() -> PipelineService:
    """Get or create pipeline service instance."""
    global _pipeline
    if _pipeline is None:
        _pipeline = PipelineService()
        _pipeline.initialize_llm()
    return _pipeline


@router.post("")
def analyze(request: AnalyzeRequest) -> SafeResponse:
    """
    Analyze a single message for emotion, intensity, and safety.

    Does not store in conversation memory.

    Args:
        request: AnalyzeRequest with text and optional context.

    Returns:
        SafeResponse with emotion analysis and recommended response.
    """
    pipeline = get_pipeline()
    response, _ = pipeline.analyze(request)
    return response
