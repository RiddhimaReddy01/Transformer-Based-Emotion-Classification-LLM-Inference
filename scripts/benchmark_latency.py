"""Benchmark latency of pipeline with p50/p95/p99 percentiles."""

import sys
import time
from pathlib import Path

import requests

# Test messages
TEST_MESSAGES = [
    "I'm feeling really happy today",
    "I'm struggling with anxiety",
    "This makes me so angry",
    "I feel completely hopeless",
    "I'm having a great time",
    "I'm worried about tomorrow",
    "This is disgusting",
    "I'm afraid of what comes next",
    "I feel neutral about this",
    "I'm thrilled with the results",
]


def benchmark_latency(backend_url: str, num_requests: int = 10) -> dict:
    """Run latency benchmark against the pipeline.

    Args:
        backend_url: URL of the FastAPI backend.
        num_requests: Number of requests to send.

    Returns:
        Dictionary with latency statistics.
    """
    print(f"Benchmarking latency with {num_requests} requests")
    print("=" * 60)

    # Check health first
    try:
        resp = requests.get(f"{backend_url}/health", timeout=2)
        if resp.status_code != 200:
            print(f"✗ Backend health check failed: {resp.status_code}")
            return {}
        print("✓ Backend is healthy\n")
    except Exception as e:
        print(f"✗ Cannot connect to backend: {e}")
        return {}

    total_latencies = []
    emotion_latencies = []
    llm_latencies = []
    successful = 0

    for i in range(num_requests):
        message = TEST_MESSAGES[i % len(TEST_MESSAGES)]

        try:
            start = time.time()
            response = requests.post(
                f"{backend_url}/analyze",
                json={"text": message},
                timeout=60,
            )
            response.raise_for_status()
            elapsed = int((time.time() - start) * 1000)  # ms

            data = response.json()
            trace = data.get("trace", {})

            total_latencies.append(trace.get("total_latency_ms", elapsed))
            emotion_latencies.append(trace.get("emotion_latency_ms", 0))
            llm_latencies.append(trace.get("llm_latency_ms", 0))
            successful += 1

            print(f"Request {i+1:2d}: {elapsed:4d}ms ✓")
        except Exception as e:
            print(f"Request {i+1:2d}: Failed - {e}")

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)
    print(f"Successful requests: {successful}/{num_requests}\n")

    def compute_percentiles(values):
        if not values:
            return {}
        sorted_vals = sorted(values)
        return {
            "min": sorted_vals[0],
            "p50": sorted_vals[int(len(sorted_vals) * 0.50)],
            "p95": sorted_vals[int(len(sorted_vals) * 0.95)],
            "p99": sorted_vals[int(len(sorted_vals) * 0.99)],
            "max": sorted_vals[-1],
            "mean": int(sum(sorted_vals) / len(sorted_vals)),
        }

    # Total latency
    total_stats = compute_percentiles(total_latencies)
    print("Total Latency (ms):")
    print(f"  Min:   {total_stats.get('min', 0):6d} ms")
    print(f"  p50:   {total_stats.get('p50', 0):6d} ms")
    print(f"  Mean:  {total_stats.get('mean', 0):6d} ms")
    print(f"  p95:   {total_stats.get('p95', 0):6d} ms")
    print(f"  p99:   {total_stats.get('p99', 0):6d} ms")
    print(f"  Max:   {total_stats.get('max', 0):6d} ms")

    # Emotion latency
    emotion_stats = compute_percentiles(emotion_latencies)
    print("\nEmotion Service Latency (ms):")
    print(f"  Min:   {emotion_stats.get('min', 0):6d} ms")
    print(f"  p50:   {emotion_stats.get('p50', 0):6d} ms")
    print(f"  p95:   {emotion_stats.get('p95', 0):6d} ms")
    print(f"  p99:   {emotion_stats.get('p99', 0):6d} ms")
    print(f"  Max:   {emotion_stats.get('max', 0):6d} ms")

    # LLM latency (only when > 0)
    llm_latencies_nonzero = [l for l in llm_latencies if l > 0]
    if llm_latencies_nonzero:
        llm_stats = compute_percentiles(llm_latencies_nonzero)
        print("\nLLM Latency (ms) [when used]:")
        print(f"  Min:   {llm_stats.get('min', 0):6d} ms")
        print(f"  p50:   {llm_stats.get('p50', 0):6d} ms")
        print(f"  p95:   {llm_stats.get('p95', 0):6d} ms")
        print(f"  p99:   {llm_stats.get('p99', 0):6d} ms")
        print(f"  Max:   {llm_stats.get('max', 0):6d} ms")
        print(f"  Count: {len(llm_latencies_nonzero)} requests")
    else:
        print("\nLLM Latency: No LLM calls made (all used templates)")

    print("\n" + "=" * 60)
    print("✓ Benchmark complete")

    return {
        "successful": successful,
        "total": num_requests,
        "total_latency": total_stats,
        "emotion_latency": emotion_stats,
        "llm_latency": llm_stats if llm_latencies_nonzero else {},
    }


if __name__ == "__main__":
    backend_url = "http://localhost:8000"
    num_requests = 10

    # Parse command-line args
    if len(sys.argv) > 1:
        backend_url = sys.argv[1]
    if len(sys.argv) > 2:
        num_requests = int(sys.argv[2])

    benchmark_latency(backend_url, num_requests)
