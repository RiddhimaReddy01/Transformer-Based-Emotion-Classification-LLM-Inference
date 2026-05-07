"""Adaptive LLM routing service based on risk and complexity."""

import logging
from typing import Optional

from app.schemas import IntensityResult, RiskResult, RoutingDecision

logger = logging.getLogger(__name__)


class RouterService:
    """Route requests to appropriate models based on risk and complexity."""

    # Model costs (estimated USD per 1M input tokens + 1M output tokens)
    MODEL_COSTS = {
        "llama3-8b-8192": 0.02,
        "llama-3.1-70b-versatile": 0.59,
        "safe_template": 0.0,  # No API cost
    }

    # Model latency budgets (milliseconds)
    LATENCY_BUDGETS = {
        "llama3-8b-8192": 3000,
        "llama-3.1-70b-versatile": 5000,
        "safe_template": 100,
    }

    def decide(
        self,
        risk: RiskResult,
        intensity: IntensityResult,
        message_length: int = 50,
    ) -> RoutingDecision:
        """
        Decide which model/approach to use based on risk and complexity.

        Routing rules:
            1. crisis / high risk              → safe_template (no API call)
            2. medium risk + uncertainty > 0.4 → llama-3.1-70b-versatile
            3. low risk + intensity < 0.4      → llama3-8b-8192
            4. low risk + intensity 0.4-0.7    → llama3-8b-8192 (with more context)
            5. default (medium uncertainty)     → llama-3.1-70b-versatile

        Args:
            risk: Risk assessment result.
            intensity: Intensity assessment result.
            message_length: Length of user message (for complexity estimation).

        Returns:
            RoutingDecision with selected model, reasoning, cost, and latency budget.

        Raises:
            ValueError: If inputs are invalid.
        """
        if not risk or not intensity:
            raise ValueError("Risk and intensity results are required")

        # Determine model
        selected_model = "llama3-8b-8192"  # Default
        routing_reason = "Default routing"

        # Rule 1: Crisis → template (no LLM)
        if risk.level == "crisis":
            selected_model = "safe_template"
            routing_reason = "Crisis detected - using safe response template"

        # Rule 2: High risk → template
        elif risk.level == "high":
            selected_model = "safe_template"
            routing_reason = "High-risk content - using safe response template"

        # Rule 3: Medium risk with high uncertainty → larger model
        elif risk.level == "medium" and intensity.uncertainty > 0.4:
            selected_model = "llama-3.1-70b-versatile"
            routing_reason = "Medium risk with high uncertainty - using larger model for nuance"

        # Rule 4: Low risk with low intensity → smaller model
        elif risk.level == "low" and intensity.intensity < 0.4:
            selected_model = "llama3-8b-8192"
            routing_reason = "Low risk and low intensity - using efficient small model"

        # Rule 5: Low risk with high complexity → consider larger model
        elif (
            risk.level == "low"
            and message_length > 200
            and intensity.uncertainty > 0.35
        ):
            selected_model = "llama-3.1-70b-versatile"
            routing_reason = "Low risk but high complexity - using larger model for quality"

        # Default fallback
        else:
            selected_model = "llama3-8b-8192"
            routing_reason = f"Standard routing for {risk.level} risk level"

        # Estimate cost
        estimated_cost = self._estimate_cost(selected_model, message_length)

        # Get latency budget
        latency_budget = LATENCY_BUDGETS.get(
            selected_model, 3000
        )

        return RoutingDecision(
            selected_model=selected_model,
            routing_reason=routing_reason,
            estimated_cost_usd=estimated_cost,
            latency_budget_ms=latency_budget,
        )

    def _estimate_cost(self, model: str, message_length: int) -> float:
        """
        Estimate API cost for the request.

        Rough estimation:
        - Input tokens ≈ message_length / 4
        - Output tokens ≈ 300 (typical response)
        - Cost = (input + output) / 1M * model_rate

        Args:
            model: Model name.
            message_length: Length of input message.

        Returns:
            Estimated cost in USD.
        """
        if model not in self.MODEL_COSTS:
            return 0.0

        # Estimate tokens
        input_tokens = max(10, message_length // 4)
        output_tokens = 300  # Typical response length

        total_tokens = input_tokens + output_tokens
        rate = self.MODEL_COSTS[model]

        # Calculate cost per token
        cost_per_token = rate / 1_000_000

        return round(total_tokens * cost_per_token, 6)

    def get_cost_per_token(self, model: str) -> float:
        """
        Get the cost per token for a model.

        Args:
            model: Model name.

        Returns:
            Cost per token in USD.
        """
        if model not in self.MODEL_COSTS:
            return 0.0

        return self.MODEL_COSTS[model] / 1_000_000


# Module-level constant for latency budgets
LATENCY_BUDGETS = {
    "llama3-8b-8192": 3000,
    "llama-3.1-70b-versatile": 5000,
    "safe_template": 100,
}
