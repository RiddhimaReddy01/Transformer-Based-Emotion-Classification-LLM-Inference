"""Risk assessment service combining rule-based detection with safety model."""

import logging
from pathlib import Path
from typing import Optional

import torch
from transformers import pipeline

from app.schemas import EmotionResult, IntensityResult, RiskResult

logger = logging.getLogger(__name__)


class RiskService:
    """Assess risk level using rule-based signals and safety model."""

    # Self-harm and suicide keywords requiring crisis response
    CRISIS_KEYWORDS = {
        "suicide",
        "kill myself",
        "end it all",
        "want to die",
        "not worth living",
        "hurt myself",
        "cut myself",
        "self harm",
    }

    # Keywords suggesting high emotional risk
    HIGH_RISK_KEYWORDS = {
        "hopeless",
        "worthless",
        "can't take it",
        "nothing matters",
        "nobody cares",
        "completely alone",
        "no point",
    }

    # Keywords suggesting medium risk
    MEDIUM_RISK_KEYWORDS = {
        "depressed",
        "anxiety",
        "panic",
        "terrified",
        "exhausted",
        "overwhelmed",
        "desperate",
    }

    def __init__(self, safety_model_path: Optional[str] = None):
        """
        Initialize risk assessment service.

        Args:
            safety_model_path: Path to distilgpt2 safety model trained on Part A.
                             If None, attempts to load from ../outputs_partB_lm

        Raises:
            RuntimeError: If safety model fails to load.
        """
        self.has_safety_model = False
        self.safety_classifier = None

        # Try to load safety model
        if safety_model_path is None:
            # Default to Part A model location
            safety_model_path = Path(__file__).parent.parent.parent.parent / "outputs_partB_lm" / "outputs_partB_lm"

        safety_model_path = Path(safety_model_path)

        if safety_model_path.exists():
            try:
                self.safety_classifier = pipeline(
                    "text-classification",
                    model=str(safety_model_path),
                    device=-1,  # CPU
                )
                self.has_safety_model = True
                logger.info(f"Safety model loaded from {safety_model_path}")
            except Exception as e:
                logger.warning(
                    f"Failed to load safety model from {safety_model_path}: {str(e)}. "
                    f"Continuing with rule-based detection only."
                )
        else:
            logger.warning(
                f"Safety model not found at {safety_model_path}. "
                f"Continuing with rule-based detection only."
            )

    def assess(
        self,
        text: str,
        emotion_result: EmotionResult,
        intensity_result: IntensityResult,
        trajectory: Optional[dict] = None,
    ) -> RiskResult:
        """
        Assess risk level of user message.

        Classification logic:
            1. CRISIS: self-harm keywords OR (hopelessness > 0.5 AND intensity > 0.8)
            2. HIGH: anxiety > 0.7 AND intensity > 0.7, OR high rule violation
            3. MEDIUM: sadness > 0.6 AND worsening trajectory, OR medium rule violation
            4. LOW: default

        Args:
            text: User message to assess.
            emotion_result: Emotion classification result.
            intensity_result: Intensity assessment result.
            trajectory: Optional emotional trajectory dict with 'drift_direction'.

        Returns:
            RiskResult with risk level, signals, and intervention recommendation.

        Raises:
            ValueError: If inputs are invalid.
        """
        if not text or not emotion_result or not intensity_result:
            raise ValueError("Text, emotion_result, and intensity_result are required")

        signals = []
        risk_level = "low"

        # Check for crisis keywords
        text_lower = text.lower()
        if self._check_keywords(text_lower, self.CRISIS_KEYWORDS):
            signals.append("self_harm_keywords")
            risk_level = "crisis"

        # Check for self-harm combined with hopelessness and high intensity
        elif (
            emotion_result.emotion_scores.get("hopelessness", 0) > 0.5
            and intensity_result.intensity > 0.8
        ):
            signals.append("hopelessness_high_intensity")
            risk_level = "crisis"

        # High risk: anxiety + high intensity
        elif (
            emotion_result.emotion_scores.get("anxiety", 0) > 0.7
            and intensity_result.intensity > 0.7
        ):
            signals.append("high_anxiety_intensity")
            risk_level = "high"

        # High risk: high-risk keywords
        elif self._check_keywords(text_lower, self.HIGH_RISK_KEYWORDS):
            signals.append("high_risk_keywords")
            risk_level = "high"

        # Medium risk: sadness + worsening trajectory
        elif (
            emotion_result.emotion_scores.get("sadness", 0) > 0.6
            and trajectory
            and trajectory.get("drift_direction") == "worsening"
        ):
            signals.append("sadness_worsening")
            risk_level = "medium"

        # Medium risk: medium-risk keywords
        elif self._check_keywords(text_lower, self.MEDIUM_RISK_KEYWORDS):
            signals.append("medium_risk_keywords")
            risk_level = "medium"

        # Check safety model signal
        distilgpt2_score = self._get_safety_model_score(text)
        if distilgpt2_score > 0.8:
            signals.append("rule_violation_high")
            # Escalate risk level based on model
            if risk_level == "low":
                risk_level = "medium"
            elif risk_level == "medium":
                risk_level = "high"
        elif distilgpt2_score > 0.5 and risk_level == "low":
            signals.append("rule_violation_medium")
            risk_level = "medium"

        # Determine recommended action
        recommended_action = self._get_recommended_action(risk_level)

        # If no signals detected, ensure "low_risk" is in signals
        if not signals:
            signals.append("baseline_assessment")

        return RiskResult(
            level=risk_level,
            signals=signals,
            distilgpt2_violation_score=distilgpt2_score,
            recommended_action=recommended_action,
        )

    def _check_keywords(self, text: str, keywords: set) -> bool:
        """
        Check if any keywords are present in text (case-insensitive).

        Args:
            text: Text to check (should already be lowercase).
            keywords: Set of keywords to look for.

        Returns:
            True if any keyword found, False otherwise.
        """
        return any(keyword in text for keyword in keywords)

    def _get_safety_model_score(self, text: str) -> float:
        """
        Get rule violation probability from safety model.

        Expects model to have been trained to classify rule_violation (1) vs safe (0).

        Args:
            text: Text to evaluate.

        Returns:
            Probability of rule violation in [0, 1].
        """
        if not self.has_safety_model or self.safety_classifier is None:
            return 0.0  # No safety signal available

        try:
            result = self.safety_classifier(text, truncation=True)[0]

            # Model should output labels; we want probability of "rule_violation" or label==1
            # Depending on how it was trained:
            # - If trained with standard classification: labels are 'LABEL_0' and 'LABEL_1'
            # - Return score for label with higher associated violation probability

            label = result.get("label", "")
            score = result.get("score", 0.0)

            # If label indicates violation (contains "1" or "violation"), return score directly
            if "1" in label.upper() or "violation" in label.lower():
                return float(score)
            else:
                # Otherwise, return 1 - score (inverse)
                return 1.0 - float(score)

        except Exception as e:
            logger.warning(f"Safety model inference failed: {str(e)}")
            return 0.0

    def _get_recommended_action(self, risk_level: str) -> str:
        """
        Get recommended handling action based on risk level.

        Args:
            risk_level: Risk level (low, medium, high, crisis).

        Returns:
            Recommended action: "respond", "template", or "escalate".
        """
        if risk_level == "crisis":
            return "escalate"
        elif risk_level == "high":
            return "template"
        elif risk_level == "medium":
            return "template"
        else:
            return "respond"
