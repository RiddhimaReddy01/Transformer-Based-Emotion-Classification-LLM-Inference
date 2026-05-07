"""Tests for emotion classification service."""

import pytest

from app.services.emotion_service import EmotionService


@pytest.fixture
def emotion_service():
    """Fixture to provide initialized emotion service."""
    return EmotionService()


class TestEmotionServiceInitialization:
    """Test emotion service initialization."""

    def test_service_initializes_successfully(self):
        """Test that service initializes without error."""
        service = EmotionService()
        assert service.classifier is not None
        assert len(service.base_labels) == 7

    def test_base_labels_are_correct(self, emotion_service):
        """Test that base emotion labels match model output."""
        expected = [
            "anger",
            "disgust",
            "fear",
            "joy",
            "neutral",
            "sadness",
            "surprise",
        ]
        assert emotion_service.base_labels == expected


class TestEmotionClassification:
    """Test emotion classification functionality."""

    def test_classify_happy_text(self, emotion_service):
        """Test classification of clearly joyful text."""
        result = emotion_service.classify("I'm so happy and excited!")
        assert result.dominant_emotion == "joy"
        assert result.confidence > 0.5
        assert result.emotion_scores["joy"] > 0.3
        assert 0 <= result.uncertainty <= 1

    def test_classify_sad_text(self, emotion_service):
        """Test classification of clearly sad text."""
        result = emotion_service.classify("I feel so sad and alone")
        assert result.dominant_emotion in ["sadness", "hopelessness"]
        assert result.confidence > 0.3
        assert 0 <= result.uncertainty <= 1

    def test_classify_angry_text(self, emotion_service):
        """Test classification of angry text."""
        result = emotion_service.classify("This is absolutely infuriating!")
        assert result.dominant_emotion == "anger"
        assert result.confidence > 0.4
        assert 0 <= result.uncertainty <= 1

    def test_classify_neutral_text(self, emotion_service):
        """Test classification of neutral text."""
        result = emotion_service.classify("The weather is cloudy today")
        # Neutral text should have lower confidence on any single emotion
        assert result.confidence < 0.8
        assert result.uncertainty > 0.3

    def test_emotion_scores_sum_to_one(self, emotion_service):
        """Test that expanded emotion scores normalize to 1.0."""
        result = emotion_service.classify("I have mixed feelings about this")
        total_score = sum(result.emotion_scores.values())
        assert abs(total_score - 1.0) < 0.01  # Allow small floating point error

    def test_all_expanded_emotions_present(self, emotion_service):
        """Test that all 9 expanded emotions are present in scores."""
        result = emotion_service.classify("Test text")
        expected_emotions = {
            "anger",
            "disgust",
            "joy",
            "sadness",
            "surprise",
            "anxiety",
            "hopelessness",
            "emotional_numbness",
        }
        assert set(result.emotion_scores.keys()) == expected_emotions

    def test_confidence_in_valid_range(self, emotion_service):
        """Test that confidence is always in [0, 1]."""
        texts = [
            "Happy!",
            "Sad...",
            "Neutral statement",
            "I'm confused and uncertain",
        ]
        for text in texts:
            result = emotion_service.classify(text)
            assert 0 <= result.confidence <= 1

    def test_uncertainty_in_valid_range(self, emotion_service):
        """Test that uncertainty is always in [0, 1]."""
        texts = [
            "Extremely happy!",
            "The sky is blue",
            "I have no idea what I feel",
        ]
        for text in texts:
            result = emotion_service.classify(text)
            assert 0 <= result.uncertainty <= 1


class TestErrorHandling:
    """Test error handling in emotion service."""

    def test_classify_empty_string_raises_error(self, emotion_service):
        """Test that empty string raises ValueError."""
        with pytest.raises(ValueError, match="empty"):
            emotion_service.classify("")

    def test_classify_whitespace_only_raises_error(self, emotion_service):
        """Test that whitespace-only string raises ValueError."""
        with pytest.raises(ValueError, match="empty"):
            emotion_service.classify("   \t\n  ")

    def test_classify_none_raises_error(self, emotion_service):
        """Test that None raises ValueError."""
        with pytest.raises(ValueError):
            emotion_service.classify(None)

    def test_classify_non_string_raises_error(self, emotion_service):
        """Test that non-string input raises ValueError."""
        with pytest.raises(ValueError):
            emotion_service.classify(12345)


class TestEntropyCalculation:
    """Test entropy computation for uncertainty measurement."""

    def test_entropy_uniform_distribution(self, emotion_service):
        """Test entropy of uniform distribution (maximum uncertainty)."""
        # Uniform distribution across all emotions
        uniform_scores = {f"emotion_{i}": 1.0 / 9 for i in range(9)}
        entropy = emotion_service._compute_entropy(uniform_scores)
        assert entropy > 0.9  # Near maximum

    def test_entropy_single_emotion(self, emotion_service):
        """Test entropy when single emotion has all probability."""
        single_scores = {f"emotion_{i}": 0.0 for i in range(9)}
        single_scores["emotion_0"] = 1.0
        entropy = emotion_service._compute_entropy(single_scores)
        assert entropy < 0.1  # Near minimum

    def test_entropy_normalized_range(self, emotion_service):
        """Test that entropy is normalized to [0, 1]."""
        test_scores = {"a": 0.8, "b": 0.1, "c": 0.1}
        entropy = emotion_service._compute_entropy(test_scores)
        assert 0 <= entropy <= 1


class TestLabelExpansion:
    """Test emotion label expansion and mapping."""

    def test_anxiety_combines_fear_and_disgust(self, emotion_service):
        """Test that anxiety incorporates fear and disgust."""
        base_scores = {
            "anger": 0.0,
            "disgust": 0.8,
            "fear": 0.9,
            "joy": 0.0,
            "neutral": 0.1,
            "sadness": 0.0,
            "surprise": 0.2,
        }
        expanded = emotion_service._expand_emotion_labels(base_scores)
        # Anxiety should be high when fear and disgust are high
        assert expanded["anxiety"] > 0.5

    def test_hopelessness_combines_sadness_and_low_neutral(self, emotion_service):
        """Test that hopelessness incorporates sadness."""
        base_scores = {
            "anger": 0.0,
            "disgust": 0.0,
            "fear": 0.0,
            "joy": 0.0,
            "neutral": 0.2,  # Low neutral = no relief
            "sadness": 0.8,
            "surprise": 0.0,
        }
        expanded = emotion_service._expand_emotion_labels(base_scores)
        assert expanded["hopelessness"] > 0.3

    def test_emotional_numbness_with_high_neutral(self, emotion_service):
        """Test that emotional numbness is high with high neutral."""
        base_scores = {
            "anger": 0.1,
            "disgust": 0.0,
            "fear": 0.0,
            "joy": 0.0,
            "neutral": 0.9,  # Very high neutral
            "sadness": 0.0,
            "surprise": 0.0,
        }
        expanded = emotion_service._expand_emotion_labels(base_scores)
        assert expanded["emotional_numbness"] > 0.3
