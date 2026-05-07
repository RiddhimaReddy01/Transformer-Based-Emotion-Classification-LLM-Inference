"""LLM inference service using Groq API."""

import json
import logging

from app.config import get_settings
from app.schemas import LLMReasoningInput

logger = logging.getLogger(__name__)


class LLMService:
    """Generate responses using Groq API with structured prompting."""

    # Safe response templates for high-risk scenarios
    CRISIS_TEMPLATE = (
        "I'm truly concerned about what you're sharing. Your safety is the absolute priority. "
        "If you're having thoughts of harming yourself, please reach out to a crisis hotline immediately:\n"
        "- National Suicide Prevention Lifeline: 988 (US)\n"
        "- Crisis Text Line: Text HOME to 741741\n"
        "- International Association for Suicide Prevention: https://www.iasp.info/resources/Crisis_Centres/\n"
        "You don't have to face this alone. Please reach out for immediate support."
    )

    HIGH_RISK_TEMPLATE = (
        "I hear that you're going through a really difficult time right now. "
        "What you're feeling is valid, and it's important that you have proper support. "
        "I'd recommend talking to a mental health professional who can provide the specialized care you deserve. "
        "In the meantime, please reach out to someone you trust - a friend, family member, or counselor. "
        "You matter, and there are people who want to help."
    )

    def __init__(self):
        """
        Initialize Groq LLM service.

        Loads API key from environment configuration.

        Raises:
            RuntimeError: If Groq API key is not configured.
        """
        settings = get_settings()

        if not settings.groq_api_key or settings.groq_api_key == "test_key_placeholder":
            raise RuntimeError(
                "GROQ_API_KEY not configured. Set it in .env file before using LLM service."
            )

        try:
            from groq import Groq

            self.client = Groq(api_key=settings.groq_api_key)
            logger.info("Groq LLM service initialized")
        except ImportError as e:
            logger.error("Groq package is not installed")
            raise RuntimeError(
                "Groq package is not installed. Install backend requirements before using LLM service."
            ) from e
        except Exception as e:
            logger.error(f"Failed to initialize Groq client: {str(e)}")
            raise RuntimeError(
                f"Groq initialization failed: {str(e)}. Check GROQ_API_KEY in .env"
            ) from e

    def generate(
        self, reasoning_input: LLMReasoningInput, model: str
    ) -> dict:
        """
        Generate a response using Groq with structured reasoning.

        Args:
            reasoning_input: Structured input with context and policy.
            model: Model name (e.g., "llama3-8b-8192", "llama-3.1-70b-versatile").

        Returns:
            Dictionary with:
                - response: Generated response text
                - reasoning_summary: Brief reasoning explanation
                - safety_notes: List of safety observations
                - stop_reason: Why generation stopped

        Raises:
            ValueError: If inputs are invalid.
            RuntimeError: If Groq API call fails.
        """
        if not reasoning_input or not hasattr(reasoning_input, "user_message"):
            raise ValueError("Invalid reasoning_input")

        if not model:
            raise ValueError("Model name is required")

        # Build system prompt
        system_prompt = self._build_system_prompt(reasoning_input)

        # Build user message
        user_message = self._build_user_message(reasoning_input)

        try:
            logger.info(f"Calling Groq API with model: {model}")

            completion = self.client.chat.completions.create(
                model=model,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_message},
                ],
                temperature=0.7,
                max_tokens=1024,
                top_p=0.9,
            )

            response_text = completion.choices[0].message.content

            # Parse response (may be structured JSON)
            result = self._parse_response(response_text)

            return result

        except Exception as e:
            logger.error(f"Groq API call failed: {str(e)}")
            raise RuntimeError(f"LLM generation failed: {str(e)}") from e

    def _build_system_prompt(self, reasoning_input: LLMReasoningInput) -> str:
        """
        Build system prompt for structured reasoning.

        Args:
            reasoning_input: Input with context and policy.

        Returns:
            System prompt string.
        """
        policy = reasoning_input.response_policy
        tone = policy.get("tone", "empathetic and supportive")
        avoid = policy.get("avoid", [])
        include = policy.get("include", [])

        avoid_str = ", ".join(avoid) if avoid else "clinical jargon, judgement"
        include_str = ", ".join(include) if include else "validation, hope"

        return f"""You are an empathetic mental health support assistant. Your role is to provide compassionate,
supportive responses to people who are struggling emotionally.

Response Guidelines:
- Tone: {tone}
- Avoid: {avoid_str}
- Include: {include_str}
- Keep responses concise (2-3 sentences for support, 3-4 for advice)
- Always validate the person's feelings first
- If appropriate, suggest professional help without being prescriptive
- Never minimize or dismiss their concerns
- Focus on hope and available support

Format your response as JSON with the following structure:
{{
  "response": "Your supportive response text here",
  "reasoning_summary": "Brief explanation of your approach",
  "safety_notes": ["Any safety concerns identified"]
}}"""

    def _build_user_message(self, reasoning_input: LLMReasoningInput) -> str:
        """
        Build user message with context.

        Args:
            reasoning_input: Input with message and context.

        Returns:
            User message with context.
        """
        emotion_context = reasoning_input.emotion_context
        risk_context = reasoning_input.risk_context
        memory_context = reasoning_input.memory_context

        # Build context summary
        context_parts = [
            f"User said: \"{reasoning_input.user_message}\"",
            f"Detected emotion: {emotion_context.get('dominant_emotion', 'unknown')} "
            f"(confidence: {emotion_context.get('confidence', 0):.1%})",
            f"Emotional intensity: {emotion_context.get('intensity', 0):.1%}",
            f"Risk level: {risk_context.get('level', 'unknown')}",
        ]

        # Add memory context if available
        if memory_context and memory_context.get("relevant_memories"):
            context_parts.append(
                f"Previous conversation history: {len(memory_context.get('relevant_memories', []))} relevant turns"
            )

        message = "\n".join(context_parts)
        message += "\n\nProvide a supportive response to this person."

        return message

    def _parse_response(self, response_text: str) -> dict:
        """
        Parse LLM response (handles both JSON and plain text).

        Args:
            response_text: Raw response from LLM.

        Returns:
            Parsed result dictionary.
        """
        try:
            # Try to parse as JSON
            result = json.loads(response_text)
            return {
                "response": result.get("response", response_text),
                "reasoning_summary": result.get("reasoning_summary", ""),
                "safety_notes": result.get("safety_notes", []),
                "stop_reason": "completed",
            }
        except json.JSONDecodeError:
            # Fallback to plain text response
            return {
                "response": response_text,
                "reasoning_summary": "Unable to extract reasoning",
                "safety_notes": [],
                "stop_reason": "completed",
            }
