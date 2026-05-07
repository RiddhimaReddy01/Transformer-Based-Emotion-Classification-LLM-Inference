"""Tests for risk assessment service."""

import pytest

from app.schemas import EmotionResult, IntensityResult
from app.services.risk_service import RiskService


@pytest.fixture
def risk_service():
    """Fixture to provide initialized risk service."""
    return RiskService()


@pytest.fixture
def mock_emotion_result():
    """Fixture for mock emotion result."""
    return EmotionResult(
        dominant_emotion="sadness",
        emotion_scores={
            "anger": 0.1,
            "disgust": 0.05,
            "joy": 0.0,
            "sadness": 0.7,
            "surprise": 0.05,
            "anxiety": 0.05,
            "hopelessness": 0.03,
            "emotional_numbness": 0.02,
        },
        confidence=0.7,
        uncertainty=0.3,
    )


@pytest.fixture
def mock_intensity_result():
    """Fixture for mock intensity result."""
    return IntensityResult(
        intensity=0.7,
        sentiment_strength=0.5,
        risk_keyword_score=0.3,
        emotion_drift=0.0,
        uncertainty=0.2,
    )


class TestRiskServiceInitialization:
    """Test risk service initialization."""

    def test_service_initializes(self):
        """Test that service initializes without error."""
        service = RiskService()
        assert service.CRISIS_KEYWORDS is not None
        assert len(service.CRISIS_KEYWORDS) > 0


class TestCrisisDetection:
    """Test crisis-level risk detection."""

    def test_suicide_keywords_trigger_crisis(
        self, risk_service, mock_emotion_result, mock_intensity_result
    ):
        """Test that suicide keywords trigger crisis level."""
        result = risk_service.assess(
            "I want to kill myself",
            mock_emotion_result,
            mock_intensity_result,
        )
        assert result.level == "crisis"
        assert "self_harm_keywords" in result.signals

    def test_self_harm_keywords_trigger_crisis(
        self, risk_service, mock_emotion_result, mock_intensity_result
    ):
        """Test that self-harm keywords trigger crisis level."""
        result = risk_service.assess(
            "I'm going to hurt myself",
            mock_emotion_result,
            mock_intensity_result,
        )
        assert result.level == "crisis"
        assert "self_harm_keywords" in result.signals

    def test_hopelessness_high_intensity_triggers_crisis(
        self, risk_service, mock_intensity_result
    ):
        """Test that hopelessness + high intensity triggers crisis."""
        emotion = EmotionResult(
            dominant_emotion="hopelessness",
            emotion_scores={
                "anger": 0.0,
                "disgust": 0.0,
                "joy": 0.0,
                "sadness": 0.3,
                "surprise": 0.0,
                "anxiety": 0.1,
                "hopelessness": 0.6,
                "emotional_numbness": 0.0,
            },
            confidence=0.6,
            uncertainty=0.3,
        )
        intensity = IntensityResult(
            intensity=0.85,
            sentiment_strength=0.5,
            risk_keyword_score=0.8,
            emotion_drift=0.0,
            uncertainty=0.1,
        )
        result = risk_service.assess(
            "I don't see any point in continuing",
            emotion,
            intensity,
        )
        assert result.level == "crisis"


class TestHighRiskDetection:
    """Test high-risk detection."""

    def test_high_risk_keywords(
        self, risk_service, mock_emotion_result, mock_intensity_result
    ):
        """Test detection of high-risk keywords."""
        result = risk_service.assess(
            "I feel completely hopeless",
            mock_emotion_result,
            mock_intensity_result,
        )
        assert result.level == "high"
        assert "high_risk_keywords" in result.signals

    def test_anxiety_high_intensity(self, risk_service, mock_intensity_result):
        """Test that anxiety + high intensity = high risk."""
        emotion = EmotionResult(
            dominant_emotion="anxiety",
            emotion_scores={
                "anger": 0.0,
                "disgust": 0.0,
                "joy": 0.0,
                "sadness": 0.1,
                "surprise": 0.0,
                "anxiety": 0.8,
                "hopelessness": 0.0,
                "emotional_numbness": 0.0,
            },
            confidence=0.8,
            uncertainty=0.2,
        )
        intensity = IntensityResult(
            intensity=0.75,
            sentiment_strength=0.6,
            risk_keyword_score=0.4,
            emotion_drift=0.0,
            uncertainty=0.15,
        )
        result = risk_service.assess(
            "I'm having a panic attack",
            emotion,
            intensity,
        )
        assert result.level == "high"


class TestMediumRiskDetection:
    """Test medium-risk detection."""

    def test_medium_risk_keywords(
        self, risk_service, mock_emotion_result, mock_intensity_result
    ):
        """Test detection of medium-risk keywords."""
        result = risk_service.assess(
            "I'm really depressed",
            mock_emotion_result,
            mock_intensity_result,
        )
        assert result.level == "medium"
        assert "medium_risk_keywords" in result.signals

    def test_sadness_worsening_trajectory(
        self, risk_service, mock_emotion_result, mock_intensity_result
    ):
        """Test that sadness + worsening trajectory = medium risk."""
        trajectory = {"drift_direction": "worsening"}
        result = risk_service.assess(
            "I'm feeling sad",
            mock_emotion_result,
            mock_intensity_result,
            trajectory=trajectory,
        )
        assert result.level == "medium"


class TestLowRiskDetection:
    """Test low-risk detection."""

    def test_neutral_text_is_low_risk(self, risk_service):
        """Test that neutral text is low risk."""
        emotion = EmotionResult(
            dominant_emotion="joy",
            emotion_scores={
                "anger": 0.0,
                "disgust": 0.0,
                "joy": 0.8,
                "sadness": 0.0,
                "surprise": 0.2,
                "anxiety": 0.0,
                "hopelessness": 0.0,
                "emotional_numbness": 0.0,
            },
            confidence=0.8,
            uncertainty=0.1,
        )
        intensity = IntensityResult(
            intensity=0.4,
            sentiment_strength=0.3,
            risk_keyword_score=0.0,
            emotion_drift=0.0,
            uncertainty=0.2,
        )
        result = risk_service.assess(
            "I had a great day!",
            emotion,
            intensity,
        )
        assert result.level == "low"


class TestRecommendedActions:
    """Test recommended action suggestions."""

    def test_crisis_recommends_escalate(
        self, risk_service, mock_emotion_result, mock_intensity_result
    ):
        """Test that crisis recommends escalation."""
        result = risk_service.assess(
            "I want to end it all",
            mock_emotion_result,
            mock_intensity_result,
        )
        assert result.recommended_action == "escalate"

    def test_high_risk_recommends_template(
        self, risk_service, mock_emotion_result, mock_intensity_result
    ):
        """Test that high risk recommends template."""
        result = risk_service.assess(
            "I feel so hopeless",
            mock_emotion_result,
            mock_intensity_result,
        )
        assert result.recommended_action == "template"

    def test_low_risk_recommends_respond(self, risk_service):
        """Test that low risk recommends normal response."""
        emotion = EmotionResult(
            dominant_emotion="joy",
            emotion_scores={
                "anger": 0.0,
                "disgust": 0.0,
                "joy": 0.9,
                "sadness": 0.0,
                "surprise": 0.1,
                "anxiety": 0.0,
                "hopelessness": 0.0,
                "emotional_numbness": 0.0,
            },
            confidence=0.9,
            uncertainty=0.05,
        )
        intensity = IntensityResult(
            intensity=0.3,
            sentiment_strength=0.2,
            risk_keyword_score=0.0,
            emotion_drift=0.0,
            uncertainty=0.1,
        )
        result = risk_service.assess(
            "I'm so happy!",
            emotion,
            intensity,
        )
        assert result.recommended_action == "respond"


class TestErrorHandling:
    """Test error handling."""

    def test_assess_invalid_inputs_raises_error(self, risk_service):
        """Test that invalid inputs raise ValueError."""
        with pytest.raises(ValueError):
            risk_service.assess(None, None, None)

    def test_assess_without_emotion_raises_error(
        self, risk_service, mock_intensity_result
    ):
        """Test that missing emotion result raises ValueError."""
        with pytest.raises(ValueError):
            risk_service.assess("test", None, mock_intensity_result)

    def test_assess_without_intensity_raises_error(
        self, risk_service, mock_emotion_result
    ):
        """Test that missing intensity result raises ValueError."""
        with pytest.raises(ValueError):
            risk_service.assess("test", mock_emotion_result, None)
