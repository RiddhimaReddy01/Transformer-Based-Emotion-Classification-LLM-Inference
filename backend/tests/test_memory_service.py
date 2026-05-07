"""Tests for conversation memory service."""

import pytest

from app.services.memory_service import ConversationTurn, MemoryService


@pytest.fixture
def memory_service(tmp_path):
    """Fixture to provide memory service with temporary storage."""
    return MemoryService(faiss_db_path=str(tmp_path / "faiss_db"))


class TestMemoryServiceInitialization:
    """Test memory service initialization."""

    def test_service_initializes_successfully(self, memory_service):
        """Test that service initializes without error."""
        assert memory_service.encoder is not None
        assert memory_service.db_path is not None


class TestConversationTurnStorage:
    """Test storing conversation turns."""

    def test_store_simple_turn(self, memory_service):
        """Test storing a single conversation turn."""
        turn = ConversationTurn(
            conversation_id="test_conv_1",
            user_id="user_1",
            text="I'm feeling sad today",
            emotion="sadness",
            intensity=0.7,
        )
        doc_id = memory_service.store(turn)
        assert doc_id is not None
        assert isinstance(doc_id, str)

    def test_store_multiple_turns(self, memory_service):
        """Test storing multiple conversation turns."""
        turns = [
            ConversationTurn(
                conversation_id="conv_multi",
                user_id="user_1",
                text=f"Message {i}",
                emotion=["sadness", "joy", "anxiety"][i % 3],
                intensity=0.5 + i * 0.1,
            )
            for i in range(5)
        ]

        doc_ids = [memory_service.store(turn) for turn in turns]
        assert len(doc_ids) == 5
        assert all(doc_id is not None for doc_id in doc_ids)

    def test_store_turn_with_emotion_scores(self, memory_service):
        """Test storing turn with detailed emotion scores."""
        turn = ConversationTurn(
            conversation_id="test_conv_scores",
            user_id="user_1",
            text="Complex emotional state",
            emotion="anxiety",
            intensity=0.6,
            emotion_scores={
                "anxiety": 0.6,
                "fear": 0.4,
                "sadness": 0.2,
            },
            risk_level="medium",
        )
        doc_id = memory_service.store(turn)
        assert doc_id is not None


class TestConversationTurnRetrieval:
    """Test retrieving conversation turns."""

    def test_retrieve_memories_from_stored_turn(self, memory_service):
        """Test semantic retrieval of stored turns."""
        # Store a reference turn
        turn = ConversationTurn(
            conversation_id="test_retrieve",
            user_id="user_1",
            text="I'm feeling anxious and stressed about work",
            emotion="anxiety",
            intensity=0.7,
        )
        memory_service.store(turn)

        # Retrieve using similar query
        context = memory_service.retrieve(
            query="work stress anxiety",
            conversation_id="test_retrieve",
            k=5,
        )

        assert context is not None
        assert not context.is_new_conversation
        assert isinstance(context.relevant_memories, list)

    def test_retrieve_from_new_conversation(self, memory_service):
        """Test retrieval from conversation with no history."""
        context = memory_service.retrieve(
            query="test query",
            conversation_id="new_conversation",
            k=5,
        )

        assert context is not None
        assert context.is_new_conversation is True
        assert len(context.relevant_memories) == 0

    def test_retrieve_with_trajectory(self, memory_service):
        """Test that retrieval includes emotional trajectory."""
        # Store multiple turns with increasing intensity
        for i in range(3):
            turn = ConversationTurn(
                conversation_id="test_trajectory",
                user_id="user_1",
                text=f"Turn {i}: I'm feeling down",
                emotion="sadness",
                intensity=0.4 + i * 0.15,
            )
            memory_service.store(turn)

        context = memory_service.retrieve(
            query="sad emotional state",
            conversation_id="test_trajectory",
            k=5,
        )

        assert context.trajectory is not None
        assert len(context.trajectory.last_5_emotions) > 0
        assert len(context.trajectory.last_5_intensities) > 0


class TestTrajectoryAnalysis:
    """Test emotional trajectory analysis."""

    def test_trajectory_detects_worsening(self, memory_service):
        """Test that trajectory detects worsening emotional state."""
        # Create a worsening trajectory
        intensities = [0.3, 0.5, 0.7, 0.8]
        for i, intensity in enumerate(intensities):
            turn = ConversationTurn(
                conversation_id="test_worsening",
                user_id="user_1",
                text=f"Turn {i}",
                emotion="sadness",
                intensity=intensity,
            )
            memory_service.store(turn)

        context = memory_service.retrieve(
            query="test",
            conversation_id="test_worsening",
            k=10,
        )

        assert context.trajectory.drift_direction == "worsening"

    def test_trajectory_detects_improving(self, memory_service):
        """Test that trajectory detects improving emotional state."""
        # Create an improving trajectory
        intensities = [0.8, 0.6, 0.4, 0.2]
        for i, intensity in enumerate(intensities):
            turn = ConversationTurn(
                conversation_id="test_improving",
                user_id="user_1",
                text=f"Turn {i}",
                emotion="sadness",
                intensity=intensity,
            )
            memory_service.store(turn)

        context = memory_service.retrieve(
            query="test",
            conversation_id="test_improving",
            k=10,
        )

        assert context.trajectory.drift_direction == "improving"

    def test_trajectory_detects_stable(self, memory_service):
        """Test that trajectory detects stable emotional state."""
        # Create a stable trajectory
        intensities = [0.5, 0.5, 0.51, 0.49]
        for i, intensity in enumerate(intensities):
            turn = ConversationTurn(
                conversation_id="test_stable",
                user_id="user_1",
                text=f"Turn {i}",
                emotion="neutral",
                intensity=intensity,
            )
            memory_service.store(turn)

        context = memory_service.retrieve(
            query="test",
            conversation_id="test_stable",
            k=10,
        )

        assert context.trajectory.drift_direction == "stable"


class TestErrorHandling:
    """Test error handling."""

    def test_store_invalid_turn_raises_error(self, memory_service):
        """Test that storing invalid turn raises ValueError."""
        with pytest.raises(ValueError):
            memory_service.store(None)

    def test_store_turn_without_conversation_id_raises_error(self, memory_service):
        """Test that turn without conversation_id raises ValueError."""
        turn = ConversationTurn(
            conversation_id="",
            user_id="user_1",
            text="test",
            emotion="sadness",
            intensity=0.5,
        )
        with pytest.raises(ValueError):
            memory_service.store(turn)

    def test_retrieve_without_query_raises_error(self, memory_service):
        """Test that retrieve without query raises ValueError."""
        with pytest.raises(ValueError):
            memory_service.retrieve("", "conv_id", k=5)

    def test_retrieve_without_conversation_id_raises_error(self, memory_service):
        """Test that retrieve without conversation_id raises ValueError."""
        with pytest.raises(ValueError):
            memory_service.retrieve("test query", "", k=5)


class TestGetAllTurns:
    """Test retrieving all conversation turns."""

    def test_get_all_turns_returns_stored_turns(self, memory_service):
        """Test that get_all_turns returns all stored turns."""
        texts = ["Turn 1", "Turn 2", "Turn 3"]
        for text in texts:
            turn = ConversationTurn(
                conversation_id="test_all_turns",
                user_id="user_1",
                text=text,
                emotion="neutral",
                intensity=0.5,
            )
            memory_service.store(turn)

        turns = memory_service.get_all_turns("test_all_turns")
        assert len(turns) == 3
        assert all(isinstance(t, dict) for t in turns)

    def test_get_all_turns_empty_conversation(self, memory_service):
        """Test get_all_turns on empty conversation."""
        turns = memory_service.get_all_turns("nonexistent_conv")
        assert turns == []
