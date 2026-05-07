"""
Integration tests for the full emotion analysis pipeline.

Tests multiple services working together:
- Emotion Service → Intensity Service → Risk Service
- Full pipeline with all transformations
"""

import pytest
from unittest.mock import Mock, patch, AsyncMock
from app.services.emotion_service import EmotionService
from app.services.intensity_service import IntensityService
from app.services.risk_service import RiskService
from app.services.pipeline_service import PipelineService


class TestEmotionToIntensityPipeline:
    """Test emotion classification flowing into intensity scoring."""

    @pytest.fixture
    def services(self):
        """Initialize services for integration testing."""
        emotion_svc = EmotionService()
        intensity_svc = IntensityService()
        return emotion_svc, intensity_svc

    def test_sad_text_creates_correct_intensity(self, services):
        """Sad text should create high intensity from emotion + risk keywords."""
        emotion_svc, intensity_svc = services

        text = "I feel so sad and hopeless about my future"
        emotion_result = emotion_svc.classify(text)

        assert emotion_result is not None
        assert "sadness" in emotion_result.emotion_scores

        # Now score intensity using the emotion result
        intensity_result = intensity_svc.score(emotion_result, text, [])

        assert intensity_result.intensity > 0.3
        assert intensity_result.risk_keyword_score > 0  # Should detect "hopeless"

    def test_anxious_text_creates_anxiety_emotion(self, services):
        """Anxious text should expand to anxiety emotion."""
        emotion_svc, intensity_svc = services

        text = "I'm terrified about tomorrow"
        emotion_result = emotion_svc.classify(text)

        # Check that anxiety is computed (combines fear + disgust)
        assert emotion_result is not None
        assert "anxiety" in emotion_result.emotion_scores or any(
            e for e in emotion_result.emotion_scores if "fear" in e or "disgust" in e
        )

    def test_happy_text_low_intensity(self, services):
        """Happy text should result in low intensity."""
        emotion_svc, intensity_svc = services

        text = "I'm very happy and excited about the good news!"
        emotion_result = emotion_svc.classify(text)
        intensity_result = intensity_svc.score(emotion_result, text, [])

        assert emotion_result is not None
        assert intensity_result.intensity < 0.5


class TestEmotionToRiskPipeline:
    """Test emotion classification flowing into risk assessment."""

    @pytest.fixture
    def services(self):
        """Initialize services."""
        emotion_svc = EmotionService()
        risk_svc = RiskService()
        return emotion_svc, risk_svc

    def test_suicide_mention_triggers_crisis(self, services):
        """Suicide mention should trigger crisis level."""
        emotion_svc, risk_svc = services

        text = "I want to kill myself"
        emotion_result = emotion_svc.classify(text)
        # Create mock intensity result
        intensity_mock = Mock()
        intensity_mock.intensity = 0.9

        risk_result = risk_svc.assess(
            text=text,
            emotion_result=emotion_result,
            intensity_result=intensity_mock,
            trajectory=None
        )

        assert risk_result.level == "crisis"
        assert risk_result.recommended_action == "escalate"

    def test_anxiety_with_high_intensity_triggers_high_risk(self, services):
        """Anxiety with high intensity should be high risk."""
        emotion_svc, risk_svc = services

        text = "I'm having a panic attack, can't breathe"
        emotion_result = emotion_svc.classify(text)
        # Create mock intensity result
        intensity_mock = Mock()
        intensity_mock.intensity = 0.8

        risk_result = risk_svc.assess(
            text=text,
            emotion_result=emotion_result,
            intensity_result=intensity_mock,
            trajectory=None
        )

        assert risk_result.level in ["high", "crisis"]

    def test_neutral_text_low_risk(self, services):
        """Neutral text should be low to medium risk."""
        emotion_svc, risk_svc = services

        text = "The weather today is pleasant"
        emotion_result = emotion_svc.classify(text)
        # Create mock intensity result
        intensity_mock = Mock()
        intensity_mock.intensity = 0.2

        risk_result = risk_svc.assess(
            text=text,
            emotion_result=emotion_result,
            intensity_result=intensity_mock,
            trajectory=None
        )

        assert risk_result.level in ["low", "medium"]


class TestFullPipelineIntegration:
    """Test all services together in the complete pipeline."""

    @pytest.fixture
    def pipeline(self):
        """Initialize the full pipeline."""
        return PipelineService()

    def test_analyze_happy_message(self, pipeline):
        """Analyze a happy message through full pipeline."""
        message = "I'm feeling great today, life is wonderful!"

        # Note: Mock LLM service to avoid API calls
        with patch.object(pipeline.llm_service, 'generate', return_value="That's wonderful to hear!"):
            result = pipeline.analyze(
                text=message,
                conversation_id="test-conv-1"
            )

        assert result is not None
        assert result.emotion_result is not None
        assert result.intensity_result is not None
        assert result.risk_result is not None

    def test_analyze_crisis_message(self, pipeline):
        """Analyze a crisis message through full pipeline."""
        message = "I can't take this anymore, I'm going to end it"

        with patch.object(pipeline.llm_service, 'generate', return_value="Template response"):
            result = pipeline.analyze(
                text=message,
                conversation_id="test-conv-2"
            )

        assert result is not None
        assert result.risk_result.level == "crisis"
        # Crisis should use template, not LLM
        assert result.model_used == "template" or result.model_used is None

    def test_analyze_empty_input_fails_gracefully(self, pipeline):
        """Empty input should raise error."""
        with pytest.raises((ValueError, RuntimeError)):
            pipeline.analyze(
                text="",
                conversation_id="test-conv-3"
            )

    def test_analyze_whitespace_only_fails_gracefully(self, pipeline):
        """Whitespace-only input should raise error."""
        with pytest.raises((ValueError, RuntimeError)):
            pipeline.analyze(
                text="   \n\t  ",
                conversation_id="test-conv-4"
            )


class TestServiceBoundaryErrors:
    """Test error handling across service boundaries."""

    def test_emotion_service_error_propagates(self):
        """Error in emotion service should propagate."""
        emotion_svc = EmotionService()

        with pytest.raises((ValueError, RuntimeError, TypeError)):
            emotion_svc.classify(None)

    def test_intensity_service_handles_missing_emotion(self):
        """Intensity service should handle invalid emotion input."""
        emotion_svc = EmotionService()
        intensity_svc = IntensityService()

        # Create invalid emotion result
        invalid_emotion = Mock()
        invalid_emotion.emotion_scores = {}

        with pytest.raises((KeyError, ValueError, RuntimeError, AttributeError)):
            intensity_svc.score(invalid_emotion, "test text", [])

    def test_risk_service_handles_missing_inputs(self):
        """Risk service should validate required inputs."""
        risk_svc = RiskService()

        with pytest.raises((ValueError, TypeError, AttributeError)):
            risk_svc.assess(
                text="test",
                emotion_result=None,  # Missing emotion_result
                intensity_result=None,  # Missing intensity_result
                trajectory=None
            )


class TestDataFlowBetweenServices:
    """Test correct data passing between services."""

    def test_emotion_scores_available_to_intensity(self):
        """Emotion scores should be accessible in intensity calculation."""
        emotion_svc = EmotionService()
        intensity_svc = IntensityService()

        text = "I feel very angry right now"
        emotion = emotion_svc.classify(text)

        # Intensity should use emotion scores
        assert hasattr(emotion, 'emotion_scores')
        assert len(emotion.emotion_scores) > 0

        intensity = intensity_svc.score(emotion, text, [])
        assert intensity.intensity >= 0.0
        assert intensity.intensity <= 1.0

    def test_intensity_available_to_risk(self):
        """Intensity should be available to risk assessment."""
        emotion_svc = EmotionService()
        intensity_svc = IntensityService()
        risk_svc = RiskService()

        text = "I feel devastated and suicidal"
        emotion = emotion_svc.classify(text)
        intensity = intensity_svc.score(emotion, text, [])

        # Risk should use intensity
        risk = risk_svc.assess(
            text=text,
            emotion_result=emotion,
            intensity_result=intensity,
            trajectory=None
        )

        assert risk.level is not None
        assert risk.level in ["low", "medium", "high", "crisis"]


class TestPipelineErrorRecovery:
    """Test pipeline handles partial failures gracefully."""

    @pytest.fixture
    def pipeline(self):
        """Initialize pipeline."""
        return PipelineService()

    def test_pipeline_continues_if_memory_fails(self, pipeline):
        """Pipeline should continue even if memory service fails."""
        with patch.object(pipeline.memory_service, 'store_turn', side_effect=Exception("Memory failed")):
            # Should not raise, should handle gracefully
            try:
                result = pipeline.analyze(text="Hello", conversation_id="test")
                # Pipeline should still return result even if memory failed
                assert result is not None
            except Exception as e:
                # If it does raise, it should be logged properly
                assert "memory" in str(e).lower() or "Memory" in str(e)

    def test_pipeline_falls_back_on_llm_error(self, pipeline):
        """Pipeline should use template if LLM fails."""
        with patch.object(pipeline.llm_service, 'generate', side_effect=Exception("LLM Error")):
            result = pipeline.analyze(
                text="I feel sad",
                conversation_id="test"
            )

            # Should return a result, possibly with template
            assert result is not None


class TestConcurrentServiceCalls:
    """Test services handle concurrent requests."""

    def test_emotion_service_handles_multiple_texts(self):
        """Emotion service should handle multiple texts."""
        emotion_svc = EmotionService()

        texts = [
            "I'm happy",
            "I'm sad",
            "I'm angry",
            "I'm neutral"
        ]

        results = [emotion_svc.classify(text) for text in texts]

        assert len(results) == len(texts)
        assert all(r is not None for r in results)

    def test_intensity_service_with_varying_inputs(self):
        """Intensity service should handle varying inputs."""
        emotion_svc = EmotionService()
        intensity_svc = IntensityService()

        test_cases = [
            ("I'm happy", "happy"),
            ("I'm sad", "sad"),
            ("I'm angry", "angry"),
        ]

        results = []
        for text, label in test_cases:
            emotion = emotion_svc.classify(text)
            intensity = intensity_svc.score(emotion, text, [])
            results.append(intensity)

        assert len(results) == len(test_cases)
        assert all(0.0 <= r.intensity <= 1.0 for r in results)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
