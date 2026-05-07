"""Emotion classification service using transformer models."""

import logging
import math
from typing import Optional

import numpy as np
from transformers import pipeline

from app.schemas import EmotionResult

logger = logging.getLogger(__name__)


class EmotionService:
    """Classify text into emotion labels and map to expanded emotion space."""

    def __init__(
        self,
        model_name: str = "j-hartmann/emotion-english-distilroberta-base",
    ):
        """
        Initialize emotion classification pipeline.

        Args:
            model_name: HuggingFace model identifier for emotion classification.

        Raises:
            RuntimeError: If model fails to load.
        """
        self.model_name = model_name
        self.base_labels = [
            "anger",
            "disgust",
            "fear",
            "joy",
            "neutral",
            "sadness",
            "surprise",
        ]

        try:
            self.classifier = pipeline(
                "text-classification",
                model=model_name,
                top_k=None,
                device=-1,  # CPU, use 0+ for GPU
            )
            logger.info(f"Emotion model loaded: {model_name}")
        except Exception as e:
            logger.error(f"Failed to load emotion model {model_name}: {str(e)}")
            raise RuntimeError(
                f"Emotion model initialization failed. Ensure model '{model_name}' "
                f"is available from HuggingFace. Install with: "
                f"python -m pip install transformers torch"
            ) from e

    def classify(self, text: str) -> EmotionResult:
        """
        Classify text into emotions with mapped labels.

        Args:
            text: Input text to classify (must be non-empty).

        Returns:
            EmotionResult with emotion scores, dominant emotion, and uncertainty.

        Raises:
            ValueError: If text is empty or None.
        """
        if not text or not isinstance(text, str):
            raise ValueError("Text must be a non-empty string")

        text = text.strip()
        if not text:
            raise ValueError("Text cannot be empty after stripping whitespace")

        try:
            # Get raw scores from base model (7 labels)
            raw_scores = self.classifier(text)[0]
            base_emotion_scores = {
                item["label"]: item["score"] for item in raw_scores
            }

            # Map to expanded 9-label emotion space
            expanded_scores = self._expand_emotion_labels(base_emotion_scores)

            # Find dominant emotion
            dominant_emotion = max(expanded_scores.items(), key=lambda x: x[1])[0]
            confidence = expanded_scores[dominant_emotion]

            # Compute uncertainty using Shannon entropy
            uncertainty = self._compute_entropy(expanded_scores)

            return EmotionResult(
                dominant_emotion=dominant_emotion,
                emotion_scores=expanded_scores,
                confidence=confidence,
                uncertainty=uncertainty,
            )

        except Exception as e:
            logger.error(f"Emotion classification failed for text: {str(e)}")
            raise RuntimeError(
                f"Emotion classification failed: {str(e)}"
            ) from e

    def _expand_emotion_labels(self, base_scores: dict[str, float]) -> dict[str, float]:
        """
        Map 7-label model output to 9-label emotional space.

        Mapping strategy:
        - anger, disgust, fear, joy, sadness, surprise: keep as-is
        - anxiety: weighted average of fear + disgust
        - hopelessness: weighted combination of sadness + low neutral confidence
        - emotional_numbness: high neutral + very low other emotions

        Args:
            base_scores: Dictionary of 7-label emotion scores.

        Returns:
            Dictionary of 9-label emotion scores (all sum to 1.0).
        """
        scores = {label: base_scores.get(label, 0.0) for label in self.base_labels}

        # Extract base 6 emotions (keep individual identity)
        expanded = {
            "anger": scores["anger"],
            "disgust": scores["disgust"],
            "joy": scores["joy"],
            "sadness": scores["sadness"],
            "surprise": scores["surprise"],
        }

        # Anxiety: combination of fear + disgust
        # Fear is immediate threat response, disgust is repulsion
        expanded["anxiety"] = 0.7 * scores["fear"] + 0.3 * scores["disgust"]

        # Hopelessness: sadness + loss of hope (indicated by low neutral)
        # When sadness is high and person doesn't feel neutral (no relief), it suggests hopelessness
        hopelessness_weight = max(
            0, (scores["sadness"] - 0.3 * scores["neutral"]) * 0.8
        )
        expanded["hopelessness"] = min(1.0, hopelessness_weight)

        # Emotional numbness: high neutral + very low emotional activation
        # Indicates shutdown/dissociation rather than lack of detected emotion
        emotional_activation = sum(
            v for k, v in scores.items() if k != "neutral"
        ) / 6
        expanded["emotional_numbness"] = max(
            0, (scores["neutral"] - 0.5 * emotional_activation) * 0.7
        )

        # Normalize so sum = 1.0
        total = sum(expanded.values())
        if total > 0:
            expanded = {k: v / total for k, v in expanded.items()}
        else:
            # Fallback: uniform distribution
            expanded = {k: 1.0 / len(expanded) for k in expanded}

        return expanded

    def _compute_entropy(self, emotion_scores: dict[str, float]) -> float:
        """
        Compute normalized Shannon entropy of emotion distribution.

        Measures uncertainty in emotion prediction. Higher entropy = more uncertainty.
        Normalized to [0, 1] where 1 = maximum uncertainty (uniform distribution).

        Args:
            emotion_scores: Dictionary of emotion scores summing to 1.0.

        Returns:
            Normalized entropy value in [0, 1].
        """
        # Filter out near-zero probabilities to avoid log(0)
        probabilities = [p for p in emotion_scores.values() if p > 1e-10]

        if not probabilities:
            return 1.0  # Maximum uncertainty if no valid probabilities

        # Shannon entropy: -sum(p * log(p))
        entropy = -sum(p * math.log(p) for p in probabilities)

        # Normalize by maximum possible entropy
        # Max entropy = log(n) where n is number of emotion categories
        n_emotions = len(emotion_scores)
        max_entropy = math.log(n_emotions) if n_emotions > 1 else 1.0

        normalized_entropy = entropy / max_entropy if max_entropy > 0 else 0.0

        # Clamp to [0, 1]
        return min(1.0, max(0.0, normalized_entropy))
