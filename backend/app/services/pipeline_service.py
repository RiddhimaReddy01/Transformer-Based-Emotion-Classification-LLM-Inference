"""Main pipeline orchestrator coordinating all services."""

import logging
import time
import uuid
from datetime import datetime
from typing import Optional

from app.config import get_settings
from app.observability.trace_logger import TraceLogger
from app.schemas import (
    AnalyzeRequest,
    ChatRequest,
    SafeResponse,
    TraceLog,
    LLMReasoningInput,
)
from app.services import (
    EmotionService,
    IntensityService,
    LLMService,
    MemoryService,
    ResponseService,
    RiskService,
    RouterService,
)

logger = logging.getLogger(__name__)


class PipelineService:
    """Orchestrate the full emotion-aware LLM pipeline."""

    def __init__(self):
        """Initialize all pipeline services."""
        self.emotion_service = EmotionService()
        self.intensity_service = IntensityService()
        self.memory_service = MemoryService()
        self.risk_service = RiskService()
        self.router_service = RouterService()
        self.response_service = ResponseService()
        self.llm_service = None  # Lazy initialize (requires API key)

        # Initialize trace logger for persistent storage
        settings = get_settings()
        self.trace_logger = TraceLogger(settings.database_url)

        logger.info("Pipeline service initialized")

    def analyze(self, request: AnalyzeRequest) -> tuple[SafeResponse, TraceLog]:
        """
        Run full pipeline on a single message (no memory storage).

        Args:
            request: AnalyzeRequest with text and optional context.

        Returns:
            Tuple of (SafeResponse, TraceLog).

        Raises:
            ValueError: If request is invalid.
        """
        if not request or not request.text:
            raise ValueError("Request must contain non-empty text")

        request_id = str(uuid.uuid4())
        start_time = time.time()

        try:
            # Phase 1: Emotion Detection
            emotion_start = time.time()
            emotion_result = self.emotion_service.classify(request.text)
            emotion_latency_ms = int((time.time() - emotion_start) * 1000)

            # Phase 2: Intensity Scoring
            intensity_result = self.intensity_service.score(
                emotion_result, request.text, []
            )

            # Phase 3: Memory Retrieval (optional)
            memory_latency_ms = 0
            memory_context = None
            trajectory = None
            if request.conversation_id:
                memory_start = time.time()
                memory_context = self.memory_service.retrieve(
                    request.text, request.conversation_id
                )
                memory_latency_ms = int((time.time() - memory_start) * 1000)
                trajectory = {
                    "drift_direction": memory_context.trajectory.drift_direction,
                    "average_intensity": memory_context.trajectory.average_intensity,
                }

            # Phase 4: Risk Assessment
            risk_result = self.risk_service.assess(
                request.text, emotion_result, intensity_result, trajectory
            )

            # Phase 5: Routing Decision
            routing_start = time.time()
            routing_decision = self.router_service.decide(
                risk_result, intensity_result, len(request.text)
            )
            routing_latency_ms = int((time.time() - routing_start) * 1000)

            # Phase 6-7: LLM Generation or Template
            llm_latency_ms = 0
            final_response = None

            if routing_decision.selected_model == "safe_template":
                # Use safe template directly
                final_response = SafeResponse(
                    response_text=(
                        self.response_service.TEMPLATES.get(
                            "crisis" if risk_result.level == "crisis" else "high_risk"
                        )
                    ),
                    safety_checked=True,
                    intervention_applied=True,
                    recommended_followup="Professional support recommended",
                    model_used="safe_template",
                )
            else:
                # Call LLM
                try:
                    llm_start = time.time()
                    reasoning_input = self._build_llm_input(
                        request.text, emotion_result, risk_result, memory_context
                    )
                    llm_output = self.llm_service.generate(
                        reasoning_input, routing_decision.selected_model
                    )
                    llm_latency_ms = int((time.time() - llm_start) * 1000)

                    # Validate response
                    final_response = self.response_service.generate(
                        llm_output.get("response", ""),
                        risk_result,
                        emotion_result,
                        use_template=False,
                    )

                except Exception as e:
                    logger.error(f"LLM generation failed: {str(e)}")
                    # Fallback to safe template
                    final_response = SafeResponse(
                        response_text=self.response_service.TEMPLATES["medium_risk"],
                        safety_checked=True,
                        intervention_applied=True,
                        recommended_followup="Professional support recommended",
                        model_used="fallback_template",
                    )

            # Create trace log
            total_latency_ms = int((time.time() - start_time) * 1000)
            trace = TraceLog(
                request_id=request_id,
                timestamp=datetime.utcnow(),
                conversation_id=request.conversation_id,
                user_id=request.user_id,
                user_message=request.text,
                dominant_emotion=emotion_result.dominant_emotion,
                emotion_confidence=emotion_result.confidence,
                intensity=intensity_result.intensity,
                risk_level=risk_result.level,
                model_used=final_response.model_used,
                response_text=final_response.response_text,
                safety_intervention=final_response.intervention_applied,
                estimated_cost_usd=routing_decision.estimated_cost_usd,
                emotion_latency_ms=emotion_latency_ms,
                memory_latency_ms=memory_latency_ms,
                routing_latency_ms=routing_latency_ms,
                llm_latency_ms=llm_latency_ms,
                total_latency_ms=total_latency_ms,
            )

            self.trace_logger.save_trace(trace)
            logger.info(
                f"Request {request_id} completed in {total_latency_ms}ms "
                f"(emotion:{emotion_latency_ms}ms, risk:{risk_result.level})"
            )

            return final_response, trace

        except Exception as e:
            logger.error(f"Pipeline failed for request {request_id}: {str(e)}")
            raise

    def chat(self, request: ChatRequest) -> tuple[SafeResponse, TraceLog]:
        """
        Run full pipeline with memory storage.

        Args:
            request: ChatRequest with message and conversation ID.

        Returns:
            Tuple of (SafeResponse, TraceLog).

        Raises:
            ValueError: If request is invalid.
        """
        # Convert to AnalyzeRequest and run pipeline
        analyze_request = AnalyzeRequest(
            text=request.text,
            conversation_id=request.conversation_id,
            user_id=request.user_id,
        )

        response, trace = self.analyze(analyze_request)

        # Store in memory
        try:
            from app.services import ConversationTurn

            turn = ConversationTurn(
                conversation_id=request.conversation_id,
                user_id=request.user_id,
                text=request.text,
                emotion=trace.dominant_emotion,
                intensity=trace.intensity,
                risk_level=trace.risk_level,
                response=response.response_text,
            )
            self.memory_service.store(turn)
        except Exception as e:
            logger.warning(f"Failed to store conversation turn: {str(e)}")

        return response, trace

    def _build_llm_input(
        self, text: str, emotion_result, risk_result, memory_context
    ) -> LLMReasoningInput:
        """Build structured LLM input from pipeline results."""
        return LLMReasoningInput(
            user_message=text,
            emotion_context={
                "dominant_emotion": emotion_result.dominant_emotion,
                "confidence": emotion_result.confidence,
                "intensity": emotion_result.emotion_scores.get(
                    emotion_result.dominant_emotion, 0
                ),
            },
            risk_context={
                "level": risk_result.level,
                "signals": risk_result.signals,
            },
            memory_context={
                "has_history": (
                    not memory_context.is_new_conversation
                    if memory_context
                    else False
                ),
                "relevant_memories": (
                    memory_context.relevant_memories if memory_context else []
                ),
            },
            response_policy={
                "tone": "empathetic and supportive",
                "avoid": ["clinical jargon", "judgement"],
                "include": ["validation", "hope"],
            },
        )

    def initialize_llm(self):
        """Lazy initialize LLM service."""
        if self.llm_service is None:
            try:
                self.llm_service = LLMService()
            except RuntimeError as e:
                logger.warning(f"LLM service initialization deferred: {str(e)}")
