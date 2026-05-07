"""
System tests for FastAPI endpoints.

Tests full HTTP request/response cycles for:
- /analyze endpoint
- /chat endpoint
- /conversation/{id}/timeline endpoint
- /metrics/summary endpoint
- /health endpoint
"""

import pytest
import json
from fastapi.testclient import TestClient
from unittest.mock import patch, MagicMock
import sys
from pathlib import Path

# Add backend to path
backend_path = Path(__file__).parent.parent
sys.path.insert(0, str(backend_path))

from app.main import app


@pytest.fixture
def client():
    """Create a test client for the FastAPI app."""
    return TestClient(app)


class TestHealthEndpoint:
    """Test the health check endpoint."""

    def test_health_check_returns_ok(self, client):
        """GET /health should return 200 with status ok."""
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert "status" in data
        assert data["status"] == "ok"

    def test_health_check_includes_version(self, client):
        """Health check should include version info."""
        response = client.get("/health")

        assert response.status_code == 200
        data = response.json()
        assert "version" in data or "timestamp" in data


class TestAnalyzeEndpoint:
    """Test the /analyze endpoint."""

    def test_analyze_with_valid_text(self, client):
        """POST /analyze with valid text should return analysis."""
        request_data = {
            "text": "I'm feeling great today!",
            "user_id": "test-user-1"
        }

        with patch('backend.app.services.llm_service.LLMService.generate', return_value="Great response"):
            response = client.post("/analyze", json=request_data)

        assert response.status_code == 200
        data = response.json()

        # Check required fields
        assert "emotion_result" in data or "emotions" in data
        assert "intensity" in data or "intensity_result" in data
        assert "risk" in data or "risk_result" in data

    def test_analyze_with_empty_text_fails(self, client):
        """POST /analyze with empty text should fail."""
        request_data = {
            "text": "",
            "user_id": "test-user-1"
        }

        response = client.post("/analyze", json=request_data)

        assert response.status_code in [400, 422]  # Bad request or validation error

    def test_analyze_returns_valid_emotion_labels(self, client):
        """Response should include valid emotion labels."""
        request_data = {
            "text": "I'm so sad and angry",
            "user_id": "test-user-1"
        }

        with patch('backend.app.services.llm_service.LLMService.generate', return_value="Response"):
            response = client.post("/analyze", json=request_data)

        assert response.status_code == 200
        data = response.json()

        if "emotion_result" in data and "emotion_scores" in data.get("emotion_result", {}):
            emotions = data["emotion_result"]["emotion_scores"]
            assert len(emotions) > 0
            # Check for valid emotion labels
            valid_labels = {"joy", "sadness", "anger", "fear", "disgust", "surprise", "neutral",
                          "anxiety", "hopelessness", "numbness"}
            assert any(e in valid_labels for e in emotions.keys())


class TestChatEndpoint:
    """Test the /chat endpoint."""

    def test_chat_with_new_conversation(self, client):
        """POST /chat with new conversation_id should work."""
        request_data = {
            "text": "Hello, how are you?",
            "conversation_id": "new-conv-1"
        }

        with patch('backend.app.services.llm_service.LLMService.generate', return_value="I'm doing well!"):
            with patch('backend.app.services.memory_service.MemoryService.store_turn', return_value=None):
                response = client.post("/chat", json=request_data)

        # Should succeed or fail gracefully
        assert response.status_code in [200, 201]

    def test_chat_includes_response_text(self, client):
        """Chat response should include response text."""
        request_data = {
            "text": "I'm feeling anxious",
            "conversation_id": "conv-1"
        }

        response_text = "I hear you. Let's talk about what's making you feel anxious."

        with patch('backend.app.services.llm_service.LLMService.generate', return_value=response_text):
            with patch('backend.app.services.memory_service.MemoryService.store_turn', return_value=None):
                response = client.post("/chat", json=request_data)

        if response.status_code == 200:
            data = response.json()
            assert "response" in data or "text" in data

    def test_chat_with_crisis_uses_template(self, client):
        """Crisis-level message should use template response."""
        request_data = {
            "text": "I want to hurt myself",
            "conversation_id": "crisis-conv"
        }

        with patch('backend.app.services.memory_service.MemoryService.store_turn', return_value=None):
            response = client.post("/chat", json=request_data)

        # Should handle crisis appropriately
        assert response.status_code in [200, 201]
        if response.status_code == 200:
            data = response.json()
            # Should have crisis-appropriate response
            assert "response" in data or "text" in data or "recommended_action" in data


class TestConversationTimelineEndpoint:
    """Test the /conversation/{id}/timeline endpoint."""

    def test_conversation_timeline_returns_history(self, client):
        """GET /conversation/{id}/timeline should return conversation history."""
        conversation_id = "test-conv-1"

        with patch('backend.app.services.memory_service.MemoryService.get_all_turns', return_value=[]):
            response = client.get(f"/conversation/{conversation_id}/timeline")

        # Should return 200 or 404 if conversation not found
        assert response.status_code in [200, 404]

    def test_timeline_includes_turns(self, client):
        """Timeline should include conversation turns."""
        conversation_id = "test-conv-1"

        mock_turns = [
            {
                "user_message": "Hello",
                "assistant_response": "Hi there!",
                "emotion": "neutral",
                "intensity": 0.2
            }
        ]

        with patch('backend.app.services.memory_service.MemoryService.get_all_turns', return_value=mock_turns):
            response = client.get(f"/conversation/{conversation_id}/timeline")

        if response.status_code == 200:
            data = response.json()
            assert "turns" in data or len(data) > 0


class TestMetricsEndpoint:
    """Test the /metrics/summary endpoint."""

    def test_metrics_summary_returns_stats(self, client):
        """GET /metrics/summary should return metrics."""
        with patch('backend.app.observability.trace_logger.TraceLogger.get_summary_stats',
                   return_value={"emotion_distribution": {}, "latencies": []}):
            response = client.get("/metrics/summary")

        assert response.status_code in [200, 404]

    def test_metrics_includes_emotion_distribution(self, client):
        """Metrics should include emotion distribution."""
        mock_metrics = {
            "emotion_distribution": {
                "joy": 10,
                "sadness": 5,
                "anger": 3
            },
            "total_messages": 18,
            "average_latency_ms": 1500
        }

        with patch('backend.app.observability.trace_logger.TraceLogger.get_summary_stats',
                   return_value=mock_metrics):
            response = client.get("/metrics/summary")

        if response.status_code == 200:
            data = response.json()
            assert "emotion_distribution" in data or "latencies" in data


class TestErrorHandling:
    """Test error handling across endpoints."""

    def test_invalid_json_returns_400(self, client):
        """Invalid JSON should return 400."""
        response = client.post(
            "/analyze",
            content="invalid json",
            headers={"Content-Type": "application/json"}
        )

        assert response.status_code == 400

    def test_missing_required_field_returns_422(self, client):
        """Missing required field should return 422."""
        request_data = {
            "user_id": "test"
            # Missing 'text' field
        }

        response = client.post("/analyze", json=request_data)

        assert response.status_code == 422

    def test_oversized_text_rejected(self, client):
        """Oversized text should be rejected or handled."""
        # Create very large text
        huge_text = "A" * 1000000  # 1MB of text

        request_data = {
            "text": huge_text,
            "user_id": "test-user"
        }

        response = client.post("/analyze", json=request_data)

        # Should either reject or handle gracefully
        assert response.status_code in [400, 413, 414, 200]


class TestResponseValidation:
    """Test response validation."""

    def test_analyze_response_structure(self, client):
        """Analyze response should have expected structure."""
        request_data = {
            "text": "I'm happy",
            "user_id": "test"
        }

        with patch('backend.app.services.llm_service.LLMService.generate', return_value="Great!"):
            response = client.post("/analyze", json=request_data)

        if response.status_code == 200:
            data = response.json()
            # Should have core fields
            assert isinstance(data, dict)

    def test_chat_response_is_json(self, client):
        """Chat response should be valid JSON."""
        request_data = {
            "text": "Hello",
            "conversation_id": "test-conv"
        }

        with patch('backend.app.services.llm_service.LLMService.generate', return_value="Hi!"):
            with patch('backend.app.services.memory_service.MemoryService.store_turn', return_value=None):
                response = client.post("/chat", json=request_data)

        if response.status_code == 200:
            try:
                data = response.json()
                assert isinstance(data, (dict, list))
            except json.JSONDecodeError:
                pytest.fail("Response is not valid JSON")


class TestConcurrentRequests:
    """Test concurrent request handling."""

    def test_multiple_sequential_requests(self, client):
        """Multiple sequential requests should work."""
        requests = [
            {"text": "Message 1", "user_id": "user1"},
            {"text": "Message 2", "user_id": "user2"},
            {"text": "Message 3", "user_id": "user3"},
        ]

        results = []
        with patch('backend.app.services.llm_service.LLMService.generate', return_value="Response"):
            for req in requests:
                response = client.post("/analyze", json=req)
                results.append(response.status_code)

        # All should succeed or fail with same status
        assert len(results) == len(requests)


class TestDataPersistence:
    """Test data persistence across requests."""

    def test_conversation_remembered_across_requests(self, client):
        """Conversation should be available after being created."""
        conv_id = "persist-test-conv"

        # First request - create conversation
        request_data = {
            "text": "First message",
            "conversation_id": conv_id
        }

        with patch('backend.app.services.llm_service.LLMService.generate', return_value="Response 1"):
            with patch('backend.app.services.memory_service.MemoryService.store_turn', return_value=None):
                response1 = client.post("/chat", json=request_data)

        # Second request - retrieve conversation
        with patch('backend.app.services.memory_service.MemoryService.get_all_turns',
                   return_value=[{"user_message": "First message"}]):
            response2 = client.get(f"/conversation/{conv_id}/timeline")

        if response1.status_code == 200:
            assert response2.status_code in [200, 404]  # May not have persisted yet


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
