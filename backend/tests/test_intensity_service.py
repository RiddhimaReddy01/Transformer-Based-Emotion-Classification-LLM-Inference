"""Tests for intensity and uncertainty scoring service."""

import pytest

from app.schemas import EmotionResult
from app.services.intensity_service import IntensityService


@pytest.fixture
def intensity_service():
    """Fixture to provide initialized intensity service."""
    return IntensityService()


@pytest.fixture
def mock_emotion_result():
    """Fixture for a mock emotion result."""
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


class TestIntensityServiceInitialization:
    """Test intensity service initialization."""

    def test_service_initializes(self):
        """Test that service initializes without error."""
        service = IntensityService()
        assert service.risk_keywords is not None
        assert len(service.risk_keywords) > 0


class TestIntensityScoring:
    """Test intensity scoring functionality."""

    def test_high_risk_text_has_high_intensity(
        self, intensity_service, mock_emotion_result
    ):
        """Test that self-harm text produces high intensity."""
        result = intensity_service.score(
            mock_emotion_result,
            "I want to hurt myself",
            [],
        )
        assert result.intensity > 0.6
        assert result.risk_keyword_score > 0.5

    def test_neutral_text_has_low_intensity(self, intensity_service):
        """Test that neutral text produces low intensity."""
        emotion = EmotionResult(
            dominant_emotion="neutral",
            emotion_scores={
                "anger": 0.05,
                "disgust": 0.05,
                "joy": 0.1,
                "sadness": 0.05,
                "surprise": 0.1,
                "anxiety": 0.05,
                "hopelessness": 0.05,
                "emotional_numbness": 0.5,
            },
            confidence=0.5,
            uncertainty=0.8,
        )
        result = intensity_service.score(emotion, "The sky is blue", [])
        assert result.intensity < 0.4

    def test_joyful_high_sentiment_has_moderate_intensity(
        self, intensity_service
    ):
        """Test that joyful text with sentiment markers is moderate intensity."""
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
            uncertainty=0.1,
        )
        result = intensity_service.score(
            emotion, "I'm absolutely thrilled!!! This is amazing!!!", []
        )
        assert 0.4 < result.intensity < 0.8
        assert result.sentiment_strength > 0.3

    def test_intensity_in_valid_range(self, intensity_service, mock_emotion_result):
        """Test that intensity is always in [0, 1]."""
        texts = [
            "Happy!",
            "Sad...",
            "I want to die",
            "The weather is nice",
            "I'm confused about everything",
        ]
        for text in texts:
            result = intensity_service.score(mock_emotion_result, text, [])
            assert 0 <= result.intensity <= 1
            assert 0 <= result.uncertainty <= 1

    def test_uncertainty_in_valid_range(self, intensity_service, mock_emotion_result):
        """Test that uncertainty is always in [0, 1]."""
        result = intensity_service.score(
            mock_emotion_result, "Some text", []
        )
        assert 0 <= result.uncertainty <= 1


class TestRiskKeywordDetection:
    """Test risk keyword detection."""

    def test_suicide_keywords_detected(self, intensity_service, mock_emotion_result):
        """Test detection of suicide-related keywords."""
        risk_texts = [
            "I want to commit suicide",
            "I want to end it all",
            "I want to kill myself",
        ]
        for text in risk_texts:
            result = intensity_service.score(mock_emotion_result, text, [])
            assert result.risk_keyword_score > 0.8

    def test_self_harm_keywords_detected(
        self, intensity_service, mock_emotion_result
    ):
        """Test detection of self-harm keywords."""
        risk_texts = [
            "I want to hurt myself",
            "I might cut myself",
            "Self harm is all I can think about",
        ]
        for text in risk_texts:
            result = intensity_service.score(mock_emotion_result, text, [])
            assert result.risk_keyword_score > 0.7

    def test_hopelessness_keywords_detected(
        self, intensity_service, mock_emotion_result
    ):
        """Test detection of hopelessness keywords."""
        risk_texts = [
            "I feel hopeless",
            "Everything is worthless",
            "There's no point to living",
        ]
        for text in risk_texts:
            result = intensity_service.score(mock_emotion_result, text, [])
            assert result.risk_keyword_score > 0.6

    def test_no_risk_keywords(self, intensity_service, mock_emotion_result):
        """Test that safe text has low risk score."""
        result = intensity_service.score(
            mock_emotion_result, "I like ice cream", []
        )
        assert result.risk_keyword_score < 0.3


class TestSentimentStrengthDetection:
    """Test sentiment strength scoring."""

    def test_exclamation_marks_increase_sentiment(
        self, intensity_service, mock_emotion_result
    ):
        """Test that exclamation marks increase sentiment strength."""
        result = intensity_service.score(
            mock_emotion_result, "I am happy! So happy!!!", []
        )
        assert result.sentiment_strength > 0.15

    def test_all_caps_increases_sentiment(
        self, intensity_service, mock_emotion_result
    ):
        """Test that ALL CAPS words increase sentiment strength."""
        result = intensity_service.score(
            mock_emotion_result, "I am SO HAPPY about this", []
        )
        assert result.sentiment_strength > 0.1

    def test_intensifier_words_increase_sentiment(
        self, intensity_service, mock_emotion_result
    ):
        """Test that intensifier words increase sentiment strength."""
        result = intensity_service.score(
            mock_emotion_result, "I am really very extremely happy", []
        )
        assert result.sentiment_strength > 0.1

    def test_repeated_characters_increase_sentiment(
        self, intensity_service, mock_emotion_result
    ):
        """Test that repeated characters increase sentiment."""
        result = intensity_service.score(
            mock_emotion_result, "I am soooo happy!!!!", []
        )
        assert result.sentiment_strength > 0.2

    def test_flat_text_has_low_sentiment(
        self, intensity_service, mock_emotion_result
    ):
        """Test that flat text has low sentiment strength."""
        result = intensity_service.score(
            mock_emotion_result, "The sky is blue", []
        )
        assert result.sentiment_strength < 0.1


class TestErrorHandling:
    """Test error handling."""

    def test_empty_text_raises_error(self, intensity_service, mock_emotion_result):
        """Test that empty text raises ValueError."""
        with pytest.raises(ValueError):
            intensity_service.score(mock_emotion_result, "", [])

    def test_invalid_emotion_result_raises_error(self, intensity_service):
        """Test that invalid emotion result raises ValueError."""
        with pytest.raises(ValueError):
            intensity_service.score(None, "test", [])

    def test_non_string_text_raises_error(
        self, intensity_service, mock_emotion_result
    ):
        """Test that non-string text raises ValueError."""
        with pytest.raises(ValueError):
            intensity_service.score(mock_emotion_result, 12345, [])
