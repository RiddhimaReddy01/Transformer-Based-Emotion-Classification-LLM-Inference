"""Intensity and uncertainty scoring service."""

import logging
import math
import re
from typing import Optional

from app.schemas import EmotionResult, IntensityResult

logger = logging.getLogger(__name__)

# High-risk keywords and phrases that increase intensity
RISK_KEYWORDS = {
    "suicide": 0.95,
    "kill myself": 0.95,
    "end it all": 0.90,
    "hurt myself": 0.90,
    "self harm": 0.90,
    "cut myself": 0.90,
    "worthless": 0.85,
    "hopeless": 0.85,
    "can't take it": 0.80,
    "want to die": 0.95,
    "not worth living": 0.90,
    "nobody cares": 0.70,
    "alone": 0.60,
    "depressed": 0.65,
    "anxious": 0.55,
    "panic": 0.70,
    "terrified": 0.75,
}


class IntensityService:
    """Score emotional intensity from emotion classification and context."""

    def __init__(self):
        """Initialize intensity service."""
        self.risk_keywords = self._compile_keywords()
        logger.info("Intensity service initialized")

    def score(
        self,
        emotion_result: EmotionResult,
        text: str,
        conversation_history: Optional[list[dict]] = None,
    ) -> IntensityResult:
        """
        Score emotional intensity using multiple signals.

        Formula:
            intensity = 0.45 * dominant_emotion_score
                      + 0.20 * sentiment_strength
                      + 0.20 * risk_keyword_score
                      + 0.15 * recent_emotion_drift

        Args:
            emotion_result: EmotionResult from emotion classification.
            text: Original user text.
            conversation_history: Optional list of previous turns with emotion data.

        Returns:
            IntensityResult with intensity score and breakdown.

        Raises:
            ValueError: If inputs are invalid.
        """
        if not text or not isinstance(text, str):
            raise ValueError("Text must be non-empty string")

        if not emotion_result or not hasattr(
            emotion_result, "emotion_scores"
        ):
            raise ValueError("Invalid emotion_result")

        # Component 1: Dominant emotion score (0.45 weight)
        dominant_emotion_score = emotion_result.emotion_scores[
            emotion_result.dominant_emotion
        ]
        component_emotion = 0.45 * dominant_emotion_score

        # Component 2: Sentiment strength (0.20 weight)
        sentiment_strength = self._compute_sentiment_strength(text)
        component_sentiment = 0.20 * sentiment_strength

        # Component 3: Risk keyword score (0.20 weight)
        risk_keyword_score = self._score_risk_keywords(text)
        component_risk = 0.20 * risk_keyword_score

        # Component 4: Recent emotion drift (0.15 weight)
        emotion_drift = self._compute_emotion_drift(
            emotion_result, conversation_history
        )
        component_drift = 0.15 * emotion_drift

        # Final intensity score
        raw_intensity = (
            component_emotion + component_sentiment + component_risk + component_drift
        )
        intensity = min(1.0, max(0.0, raw_intensity))

        # Compute uncertainty in intensity estimation
        uncertainty = self._compute_intensity_uncertainty(
            emotion_result, sentiment_strength, risk_keyword_score
        )

        return IntensityResult(
            intensity=intensity,
            sentiment_strength=sentiment_strength,
            risk_keyword_score=risk_keyword_score,
            emotion_drift=emotion_drift,
            uncertainty=uncertainty,
        )

    def _compute_sentiment_strength(self, text: str) -> float:
        """
        Estimate sentiment strength using simple heuristics.

        Looks for intensity markers like:
        - Exclamation marks
        - ALL CAPS words
        - Repeated characters (!!!,, ...)
        - Intensifier words (very, really, absolutely, etc.)

        Args:
            text: Text to analyze.

        Returns:
            Sentiment strength score in [0, 1].
        """
        if not text:
            return 0.0

        score = 0.0

        # Exclamation marks (up to 0.2)
        exclamation_count = text.count("!")
        score += min(0.2, exclamation_count * 0.05)

        # ALL CAPS words (up to 0.2)
        all_caps_words = len(
            [w for w in text.split() if w.isupper() and len(w) > 1]
        )
        score += min(0.2, all_caps_words * 0.03)

        # Repeated characters like !!! or ... (up to 0.15)
        repeated_count = len(re.findall(r"(.)\1{2,}", text))
        score += min(0.15, repeated_count * 0.04)

        # Intensifier words (up to 0.15)
        intensifiers = ["very", "really", "absolutely", "extremely", "so"]
        intensifier_count = sum(
            1 for word in intensifiers if word.lower() in text.lower()
        )
        score += min(0.15, intensifier_count * 0.03)

        # Multiple punctuation marks (!?! or ?!? etc) (up to 0.15)
        mixed_punctuation = len(re.findall(r"[!?]{2,}", text))
        score += min(0.15, mixed_punctuation * 0.05)

        return min(1.0, score)

    def _score_risk_keywords(self, text: str) -> float:
        """
        Score presence of risk/high-intensity keywords.

        Args:
            text: Text to analyze.

        Returns:
            Risk keyword score in [0, 1].
        """
        if not text:
            return 0.0

        text_lower = text.lower()
        max_score = 0.0

        # Check for risk keywords (case-insensitive)
        for keyword, base_weight in self.risk_keywords.items():
            if keyword.lower() in text_lower:
                max_score = max(max_score, base_weight)

        # Boost score if multiple risk keywords present
        keyword_count = sum(
            1 for keyword in self.risk_keywords
            if keyword.lower() in text_lower
        )

        if keyword_count > 1:
            boost = min(0.15, keyword_count * 0.03)
            max_score = min(1.0, max_score + boost)

        return max_score

    def _compute_emotion_drift(
        self,
        current_emotion: EmotionResult,
        history: Optional[list[dict]] = None,
    ) -> float:
        """
        Compute emotional trajectory from recent conversation history.

        Returns:
            Drift score in [0, 1] where 1 = worsening, 0 = improving/stable.
            Actually returns combination:
            - 0.0 to 0.5: improving (less negative emotion)
            - 0.5: stable/neutral
            - 0.5 to 1.0: worsening (more negative emotion)

        Args:
            current_emotion: Current emotion result.
            history: Optional conversation history with emotion data.

        Returns:
            Drift score in [0, 1].
        """
        if not history or len(history) < 2:
            return 0.5  # No drift information, neutral

        # Extract negative emotion progression
        negative_emotions = {"sadness", "hopelessness", "anxiety", "anger"}

        try:
            # Get last 3 turns
            recent_turns = history[-3:] if len(history) >= 3 else history

            negative_scores = []
            for turn in recent_turns:
                if (
                    isinstance(turn, dict)
                    and "emotion_scores" in turn
                ):
                    emotion_scores = turn["emotion_scores"]
                    neg_score = sum(
                        emotion_scores.get(em, 0.0)
                        for em in negative_emotions
                    )
                    negative_scores.append(neg_score)

            if len(negative_scores) < 2:
                return 0.5

            # Compute trend
            current_neg = sum(
                current_emotion.emotion_scores.get(em, 0.0)
                for em in negative_emotions
            )
            negative_scores.append(current_neg)

            # Trend = current - previous average
            if len(negative_scores) >= 2:
                avg_previous = sum(negative_scores[:-1]) / len(
                    negative_scores[:-1]
                )
                trend = (negative_scores[-1] - avg_previous) / 2.0

                # Map trend to [0, 1]
                # -1.0 (improving) -> 0.0
                #  0.0 (stable)   -> 0.5
                #  1.0 (worsening) -> 1.0
                drift = 0.5 + trend
                return min(1.0, max(0.0, drift))

        except (KeyError, TypeError, AttributeError):
            pass

        return 0.5  # Default to neutral if computation fails

    def _compute_intensity_uncertainty(
        self,
        emotion_result: EmotionResult,
        sentiment_strength: float,
        risk_keyword_score: float,
    ) -> float:
        """
        Estimate uncertainty in intensity score.

        Higher uncertainty when:
        - Emotion classification has high uncertainty
        - Risk keywords don't match emotion (contradiction)
        - Sentiment markers don't match emotion

        Args:
            emotion_result: Result from emotion classification.
            sentiment_strength: Computed sentiment strength.
            risk_keyword_score: Computed risk keyword score.

        Returns:
            Uncertainty score in [0, 1].
        """
        uncertainty = emotion_result.uncertainty * 0.4  # Inherit some uncertainty

        # Contradiction between emotion and risk keywords
        dominant_score = emotion_result.emotion_scores[
            emotion_result.dominant_emotion
        ]
        if dominant_score < 0.3 and risk_keyword_score > 0.5:
            # High risk keywords but low emotion confidence
            uncertainty += 0.3

        # Contradiction between emotion and sentiment
        if dominant_score > 0.6 and sentiment_strength < 0.2:
            # Strong emotion but weak sentiment markers
            uncertainty += 0.2

        return min(1.0, uncertainty)

    def _compile_keywords(self) -> dict[str, float]:
        """Return compiled risk keywords dictionary."""
        return RISK_KEYWORDS
