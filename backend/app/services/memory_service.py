"""Conversation memory service using FAISS for semantic search."""

import json
import logging
from pathlib import Path
from typing import Optional

import faiss
import numpy as np
from sentence_transformers import SentenceTransformer

from app.config import get_settings
from app.schemas import MemoryContext, TrajectorySnapshot

logger = logging.getLogger(__name__)


class ConversationTurn:
    """Represents a single conversation turn."""

    def __init__(
        self,
        conversation_id: str,
        user_id: Optional[str],
        text: str,
        emotion: str,
        intensity: float,
        emotion_scores: Optional[dict] = None,
        risk_level: Optional[str] = None,
        response: Optional[str] = None,
    ):
        """Initialize conversation turn."""
        self.conversation_id = conversation_id
        self.user_id = user_id
        self.text = text
        self.emotion = emotion
        self.intensity = intensity
        self.emotion_scores = emotion_scores or {}
        self.risk_level = risk_level
        self.response = response

    def to_dict(self) -> dict:
        """Convert turn to dictionary."""
        return {
            "conversation_id": self.conversation_id,
            "user_id": self.user_id or "unknown",
            "text": self.text,
            "emotion": self.emotion,
            "intensity": self.intensity,
            "emotion_scores": self.emotion_scores,
            "risk_level": self.risk_level or "unknown",
            "response": self.response or "",
        }


class MemoryService:
    """Manage conversation memory with semantic search using FAISS."""

    def __init__(self, faiss_db_path: Optional[str] = None):
        """
        Initialize memory service with FAISS.

        Args:
            faiss_db_path: Path to store FAISS indices and metadata.

        Raises:
            RuntimeError: If initialization fails.
        """
        try:
            if faiss_db_path is None:
                faiss_db_path = get_settings().faiss_db_path

            self.db_path = Path(faiss_db_path)
            self.db_path.mkdir(parents=True, exist_ok=True)

            # Load embedding model
            self.encoder = SentenceTransformer("all-MiniLM-L6-v2")

            # In-memory cache for loaded stores
            # Format: {conversation_id: {"index": faiss.Index, "documents": list, "metadatas": list}}
            self._stores = {}

            logger.info(f"Memory service initialized with FAISS at {faiss_db_path}")

        except Exception as e:
            logger.error(f"Failed to initialize FAISS memory service: {str(e)}")
            raise RuntimeError(
                f"Memory service initialization failed: {str(e)}"
            ) from e

    def _get_or_load_store(self, conversation_id: str) -> dict:
        """
        Get or load store for a conversation.

        Args:
            conversation_id: ID of the conversation.

        Returns:
            Dictionary with 'index', 'documents', and 'metadatas'.
        """
        if conversation_id in self._stores:
            return self._stores[conversation_id]

        # Try to load from disk
        index_path = self.db_path / f"{conversation_id}.index"
        metadata_path = self.db_path / f"{conversation_id}.json"

        if index_path.exists() and metadata_path.exists():
            try:
                index = faiss.read_index(str(index_path))
                with open(metadata_path) as f:
                    data = json.load(f)
                store = {
                    "index": index,
                    "documents": data.get("documents", []),
                    "metadatas": data.get("metadatas", []),
                }
                self._stores[conversation_id] = store
                return store
            except Exception as e:
                logger.warning(f"Failed to load store for {conversation_id}: {e}")

        # Create new empty store
        index = faiss.IndexFlatIP(384)  # 384 dimensions for all-MiniLM-L6-v2
        store = {
            "index": index,
            "documents": [],
            "metadatas": [],
        }
        self._stores[conversation_id] = store
        return store

    def _save_store(self, conversation_id: str) -> None:
        """
        Save store to disk.

        Args:
            conversation_id: ID of the conversation.
        """
        if conversation_id not in self._stores:
            return

        store = self._stores[conversation_id]
        try:
            index_path = self.db_path / f"{conversation_id}.index"
            metadata_path = self.db_path / f"{conversation_id}.json"

            faiss.write_index(store["index"], str(index_path))

            with open(metadata_path, "w") as f:
                json.dump(
                    {
                        "documents": store["documents"],
                        "metadatas": store["metadatas"],
                    },
                    f,
                )
        except Exception as e:
            logger.error(f"Failed to save store for {conversation_id}: {e}")

    def _embed(self, text: str) -> np.ndarray:
        """
        Embed text using SentenceTransformer.

        Args:
            text: Text to embed.

        Returns:
            Normalized embedding as float32 array of shape (1, 384).
        """
        vec = self.encoder.encode([text])[0]
        # Normalize for cosine similarity via inner product
        vec = vec / np.linalg.norm(vec)
        return vec.reshape(1, -1).astype("float32")

    def store(self, turn: ConversationTurn) -> str:
        """
        Store a conversation turn in memory.

        Args:
            turn: ConversationTurn to store.

        Returns:
            Document ID.

        Raises:
            ValueError: If turn data is invalid.
        """
        if not turn or not isinstance(turn, ConversationTurn):
            raise ValueError("Invalid ConversationTurn")

        if not turn.text or not turn.conversation_id:
            raise ValueError("Turn must have text and conversation_id")

        try:
            # Get or load store
            store = self._get_or_load_store(turn.conversation_id)

            # Embed and add to index
            vec = self._embed(turn.text)
            store["index"].add(vec)

            # Store document and metadata
            store["documents"].append(turn.text)
            metadata = {
                "conversation_id": turn.conversation_id,
                "user_id": turn.user_id or "unknown",
                "emotion": turn.emotion,
                "intensity": float(turn.intensity),
                "risk_level": turn.risk_level or "unknown",
            }
            store["metadatas"].append(metadata)

            # Save to disk
            self._save_store(turn.conversation_id)

            doc_id = f"{turn.conversation_id}_{len(store['documents']) - 1}"
            logger.debug(f"Stored turn: {doc_id}")
            return doc_id

        except Exception as e:
            logger.error(f"Failed to store conversation turn: {str(e)}")
            raise RuntimeError(f"Failed to store turn: {str(e)}") from e

    def retrieve(
        self,
        query: str,
        conversation_id: str,
        k: int = 5,
    ) -> MemoryContext:
        """
        Retrieve relevant conversation turns using semantic search.

        Args:
            query: Query text (e.g., current user message or emotion query).
            conversation_id: Conversation ID to filter results.
            k: Number of relevant memories to retrieve.

        Returns:
            MemoryContext with relevant memories and trajectory.

        Raises:
            ValueError: If inputs are invalid.
        """
        if not query or not conversation_id:
            raise ValueError("Query and conversation_id are required")

        try:
            store = self._get_or_load_store(conversation_id)

            # Return empty context if no documents
            if store["index"].ntotal == 0:
                return MemoryContext(
                    relevant_memories=[],
                    trajectory=TrajectorySnapshot(
                        last_5_emotions=[],
                        last_5_intensities=[],
                        drift_direction="stable",
                        average_intensity=0.0,
                    ),
                    is_new_conversation=True,
                )

            # Embed query and search
            query_vec = self._embed(query)
            num_results = min(k, store["index"].ntotal)
            distances, indices = store["index"].search(query_vec, num_results)

            # Build relevant memories
            relevant_memories = []
            for i in range(num_results):
                idx = int(indices[0][i])
                distance = float(distances[0][i])
                metadata = store["metadatas"][idx]
                memory = {
                    "text": store["documents"][idx],
                    "emotion": metadata.get("emotion"),
                    "intensity": metadata.get("intensity"),
                    "distance": distance,
                }
                relevant_memories.append(memory)

            # Get emotional trajectory
            trajectory = self._get_trajectory(conversation_id)

            return MemoryContext(
                relevant_memories=relevant_memories,
                trajectory=trajectory,
                is_new_conversation=False,
            )

        except Exception as e:
            logger.error(f"Failed to retrieve memories: {str(e)}")
            # Return empty context on failure
            return MemoryContext(
                relevant_memories=[],
                trajectory=TrajectorySnapshot(
                    last_5_emotions=[],
                    last_5_intensities=[],
                    drift_direction="stable",
                    average_intensity=0.0,
                ),
                is_new_conversation=True,
            )

    def _get_trajectory(self, conversation_id: str) -> TrajectorySnapshot:
        """
        Get emotional trajectory for a conversation.

        Args:
            conversation_id: Conversation to analyze.

        Returns:
            TrajectorySnapshot with emotion history and trends.
        """
        try:
            store = self._get_or_load_store(conversation_id)

            if not store["metadatas"]:
                return TrajectorySnapshot(
                    last_5_emotions=[],
                    last_5_intensities=[],
                    drift_direction="stable",
                    average_intensity=0.0,
                )

            # Extract emotion data
            emotions = []
            intensities = []

            for metadata in store["metadatas"]:
                emotions.append(metadata.get("emotion", "unknown"))
                intensities.append(float(metadata.get("intensity", 0.5)))

            # Last 5 turns
            last_5_emotions = emotions[-5:] if len(emotions) > 5 else emotions
            last_5_intensities = (
                intensities[-5:] if len(intensities) > 5 else intensities
            )

            # Compute drift direction
            if len(intensities) >= 2:
                avg_old = sum(intensities[:-1]) / len(intensities[:-1])
                avg_new = intensities[-1]
                drift_delta = avg_new - avg_old

                if drift_delta > 0.1:
                    drift_direction = "worsening"
                elif drift_delta < -0.1:
                    drift_direction = "improving"
                else:
                    drift_direction = "stable"
            else:
                drift_direction = "stable"

            avg_intensity = sum(intensities) / len(intensities) if intensities else 0.0

            return TrajectorySnapshot(
                last_5_emotions=last_5_emotions,
                last_5_intensities=last_5_intensities,
                drift_direction=drift_direction,
                average_intensity=avg_intensity,
            )

        except Exception as e:
            logger.warning(f"Failed to compute trajectory: {str(e)}")
            return TrajectorySnapshot(
                last_5_emotions=[],
                last_5_intensities=[],
                drift_direction="stable",
                average_intensity=0.0,
            )

    def get_all_turns(self, conversation_id: str) -> list[dict]:
        """
        Get all turns for a conversation.

        Args:
            conversation_id: Conversation to retrieve.

        Returns:
            List of turn dictionaries.
        """
        try:
            store = self._get_or_load_store(conversation_id)

            turns = []
            for i, doc in enumerate(store["documents"]):
                metadata = store["metadatas"][i]
                turn = {
                    "text": doc,
                    "emotion": metadata.get("emotion"),
                    "intensity": metadata.get("intensity"),
                    "risk_level": metadata.get("risk_level"),
                }
                turns.append(turn)

            return turns

        except Exception as e:
            logger.error(f"Failed to get conversation turns: {str(e)}")
            return []
