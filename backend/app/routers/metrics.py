"""Metrics and monitoring endpoints."""

from statistics import median, quantiles

from fastapi import APIRouter

from app.services.pipeline_service import PipelineService

router = APIRouter(prefix="/metrics", tags=["metrics"])

# Global pipeline instance
_pipeline = None


def get_pipeline() -> PipelineService:
    """Get or create pipeline service instance."""
    global _pipeline
    if _pipeline is None:
        _pipeline = PipelineService()
    return _pipeline


@router.get("/summary")
def get_metrics_summary() -> dict:
    """
    Get aggregate metrics from the system.

    Returns emotion distribution, latency stats, route frequency, cost totals.
    """
    pipeline = get_pipeline()
    # Load persistent traces from SQLite instead of in-memory list
    logs = pipeline.trace_logger.load_all_traces()

    if not logs:
        return {
            "emotion_distribution": {},
            "latency_stats": {
                "p50_ms": 0,
                "p95_ms": 0,
                "p99_ms": 0,
            },
            "route_frequency": {},
            "safety_fallback_rate": 0.0,
            "total_cost_usd": 0.0,
            "total_requests": 0,
        }

    # Emotion distribution
    emotion_counts = {}
    for log in logs:
        emotion = log.dominant_emotion
        emotion_counts[emotion] = emotion_counts.get(emotion, 0) + 1

    emotion_distribution = {
        emotion: round(count / len(logs), 3)
        for emotion, count in emotion_counts.items()
    }

    # Latency stats
    total_latencies = [log.total_latency_ms for log in logs]
    emotion_latencies = [log.emotion_latency_ms for log in logs]
    llm_latencies = [log.llm_latency_ms for log in logs if log.llm_latency_ms > 0]

    def compute_percentiles(values):
        if len(values) < 2:
            return values[0] if values else 0
        sorted_vals = sorted(values)
        return {
            "p50": int(median(sorted_vals)),
            "p95": int(sorted_vals[int(len(sorted_vals) * 0.95)] if len(sorted_vals) > 1 else sorted_vals[0]),
            "p99": int(sorted_vals[int(len(sorted_vals) * 0.99)] if len(sorted_vals) > 1 else sorted_vals[0]),
        }

    latency_stats = {
        "total_ms": compute_percentiles(total_latencies),
        "emotion_ms": compute_percentiles(emotion_latencies),
        "llm_ms": compute_percentiles(llm_latencies) if llm_latencies else {"p50": 0, "p95": 0, "p99": 0},
    }

    # Route frequency
    route_counts = {}
    for log in logs:
        model = log.model_used
        route_counts[model] = route_counts.get(model, 0) + 1

    route_frequency = {
        model: round(count / len(logs), 3)
        for model, count in route_counts.items()
    }

    # Safety fallback rate
    safety_fallbacks = sum(
        1 for log in logs if log.safety_intervention
    )
    safety_fallback_rate = round(safety_fallbacks / len(logs), 3)

    # Risk distribution
    risk_counts = {}
    for log in logs:
        risk = log.risk_level
        risk_counts[risk] = risk_counts.get(risk, 0) + 1

    risk_distribution = {
        risk: round(count / len(logs), 3)
        for risk, count in risk_counts.items()
    }

    # Cost
    total_cost_usd = round(
        sum(log.estimated_cost_usd for log in logs), 6
    )

    return {
        "total_requests": len(logs),
        "emotion_distribution": emotion_distribution,
        "risk_distribution": risk_distribution,
        "latency_stats": latency_stats,
        "route_frequency": route_frequency,
        "safety_fallback_rate": safety_fallback_rate,
        "total_cost_usd": total_cost_usd,
        "avg_cost_per_request": round(total_cost_usd / len(logs), 6) if logs else 0,
    }
