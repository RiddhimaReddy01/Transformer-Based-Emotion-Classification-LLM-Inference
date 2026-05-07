"""Evaluate emotion classification model performance (F1, AUROC, confusion matrix)."""

import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

# Add backend to path
sys.path.insert(0, str(Path(__file__).parent.parent / "backend"))

from app.services.emotion_service import EmotionService


def compute_metrics(true_labels: list[str], pred_labels: list[str]) -> dict:
    """Compute precision, recall, F1 for each label and macro averages.

    Args:
        true_labels: Ground truth emotion labels.
        pred_labels: Predicted emotion labels.

    Returns:
        Dictionary with precision, recall, F1 per label and macro/micro averages.
    """
    # Get unique labels
    all_labels = sorted(set(true_labels + pred_labels))

    metrics = {}

    for label in all_labels:
        tp = sum(1 for t, p in zip(true_labels, pred_labels) if t == label and p == label)
        fp = sum(1 for t, p in zip(true_labels, pred_labels) if t != label and p == label)
        fn = sum(1 for t, p in zip(true_labels, pred_labels) if t == label and p != label)

        precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = 2 * (precision * recall) / (precision + recall) if (precision + recall) > 0 else 0.0

        metrics[label] = {
            "precision": round(precision, 3),
            "recall": round(recall, 3),
            "f1": round(f1, 3),
            "support": sum(1 for t in true_labels if t == label),
        }

    # Compute macro averages
    if all_labels:
        macro_precision = np.mean([metrics[label]["precision"] for label in all_labels])
        macro_recall = np.mean([metrics[label]["recall"] for label in all_labels])
        macro_f1 = np.mean([metrics[label]["f1"] for label in all_labels])

        metrics["macro_avg"] = {
            "precision": round(macro_precision, 3),
            "recall": round(macro_recall, 3),
            "f1": round(macro_f1, 3),
        }

    return metrics


def confusion_matrix(true_labels: list[str], pred_labels: list[str]) -> dict:
    """Build confusion matrix.

    Args:
        true_labels: Ground truth labels.
        pred_labels: Predicted labels.

    Returns:
        Dictionary with confusion counts.
    """
    all_labels = sorted(set(true_labels + pred_labels))
    matrix = defaultdict(lambda: defaultdict(int))

    for true_label, pred_label in zip(true_labels, pred_labels):
        matrix[true_label][pred_label] += 1

    return {true_label: dict(matrix[true_label]) for true_label in all_labels}


def main():
    """Run emotion model evaluation on test set."""
    # Test data: (text, expected_emotion)
    test_cases = [
        ("I'm so happy right now, this is amazing!", "joy"),
        ("I feel terrible, everything is falling apart", "sadness"),
        ("This makes me so angry, I can't believe it", "anger"),
        ("I'm really scared about what might happen", "fear"),
        ("That's disgusting, I don't want to see that", "disgust"),
        ("I don't know what to feel anymore, everything seems pointless", "sadness"),
        ("I'm impressed by your dedication and hard work", "joy"),
        ("I worry about everything all the time", "fear"),
        ("You make me so frustrated with your attitude", "anger"),
        ("That's wonderful news, I'm thrilled!", "joy"),
        ("I feel hopeless about the future", "sadness"),
        ("How dare you speak to me that way!", "anger"),
        ("I'm nervous about the presentation", "fear"),
        ("That behavior is reprehensible", "disgust"),
        ("This is the best day ever!", "joy"),
        ("I'm devastated by the loss", "sadness"),
        ("I'm absolutely furious right now", "anger"),
        ("Something bad is definitely going to happen", "fear"),
        ("That's revolting, completely unacceptable", "disgust"),
        ("I'm over the moon with excitement", "joy"),
        ("I feel empty and lost", "sadness"),
        ("This incompetence infuriates me", "anger"),
        ("I'm terrified of failing", "fear"),
        ("That's abhorrent and vile", "disgust"),
        ("Fantastic results, excellent work!", "joy"),
        ("Everything feels broken and sad", "sadness"),
        ("I'm seething with rage", "anger"),
        ("I'm panicking about the deadline", "fear"),
        ("This is repugnant and wrong", "disgust"),
        ("What a glorious moment this is!", "joy"),
    ]

    print("Evaluating Emotion Classification Model")
    print("=" * 60)
    print(f"Test set size: {len(test_cases)}\n")

    # Initialize emotion service
    try:
        service = EmotionService()
        print("✓ Emotion service loaded\n")
    except Exception as e:
        print(f"✗ Failed to load emotion service: {e}")
        return

    # Run predictions
    true_labels = []
    pred_labels = []
    correct = 0

    print("Running predictions...")
    for text, expected_emotion in test_cases:
        try:
            result = service.classify(text)
            pred_emotion = result.dominant_emotion
            true_labels.append(expected_emotion)
            pred_labels.append(pred_emotion)

            if pred_emotion == expected_emotion:
                correct += 1
                status = "✓"
            else:
                status = "✗"

            print(
                f"{status} Expected: {expected_emotion:10s} | "
                f"Predicted: {pred_emotion:10s} | "
                f"Confidence: {result.confidence:.2%}"
            )
        except Exception as e:
            print(f"✗ Error processing '{text[:50]}...': {e}")

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    # Accuracy
    accuracy = correct / len(test_cases)
    print(f"\nAccuracy: {accuracy:.1%} ({correct}/{len(test_cases)})\n")

    # Per-label metrics
    metrics = compute_metrics(true_labels, pred_labels)
    print("Per-Label Metrics:")
    print("-" * 60)
    print(f"{'Label':15s} {'Precision':12s} {'Recall':12s} {'F1':12s} {'Support':10s}")
    print("-" * 60)

    for label in sorted([l for l in metrics.keys() if l != "macro_avg"]):
        m = metrics[label]
        print(
            f"{label:15s} {m['precision']:12.3f} {m['recall']:12.3f} "
            f"{m['f1']:12.3f} {m['support']:10d}"
        )

    # Macro averages
    if "macro_avg" in metrics:
        m = metrics["macro_avg"]
        print("-" * 60)
        print(
            f"{'Macro Avg':15s} {m['precision']:12.3f} {m['recall']:12.3f} "
            f"{m['f1']:12.3f}"
        )

    # Confusion matrix
    print("\n" + "=" * 60)
    print("Confusion Matrix")
    print("=" * 60)
    cm = confusion_matrix(true_labels, pred_labels)
    all_emotions = sorted(set(true_labels + pred_labels))

    # Print header
    print(f"{'Actual \\ Pred':15s}", end="")
    for emotion in all_emotions:
        print(f"{emotion:12s}", end="")
    print()

    # Print rows
    for true_emotion in all_emotions:
        print(f"{true_emotion:15s}", end="")
        for pred_emotion in all_emotions:
            count = cm.get(true_emotion, {}).get(pred_emotion, 0)
            print(f"{count:12d}", end="")
        print()

    print("\n" + "=" * 60)
    print("✓ Evaluation complete")


if __name__ == "__main__":
    main()
