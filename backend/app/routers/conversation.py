"""Conversation history and timeline endpoints."""

from fastapi import APIRouter

from app.services.pipeline_service import PipelineService

router = APIRouter(prefix="/conversation", tags=["conversation"])

# Global pipeline instance
_pipeline = None


def get_pipeline() -> PipelineService:
    """Get or create pipeline service instance."""
    global _pipeline
    if _pipeline is None:
        _pipeline = PipelineService()
    return _pipeline


@router.get("/{conversation_id}/timeline")
def get_conversation_timeline(conversation_id: str) -> dict:
    """
    Get the full conversation timeline with emotions and trajectory.

    Returns all turns for this conversation with emotion analysis.

    Args:
        conversation_id: Conversation to retrieve.

    Returns:
        Dictionary with turns list and emotional trajectory.
    """
    pipeline = get_pipeline()

    # Get all turns from memory
    turns = pipeline.memory_service.get_all_turns(conversation_id)

    # Get trajectory
    context = pipeline.memory_service.retrieve(
        "summary", conversation_id, k=1
    )

    return {
        "conversation_id": conversation_id,
        "turns": turns,
        "trajectory": {
            "last_5_emotions": context.trajectory.last_5_emotions,
            "last_5_intensities": context.trajectory.last_5_intensities,
            "drift_direction": context.trajectory.drift_direction,
            "average_intensity": context.trajectory.average_intensity,
        },
        "turn_count": len(turns),
    }
