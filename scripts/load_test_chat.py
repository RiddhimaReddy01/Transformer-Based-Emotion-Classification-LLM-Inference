"""Load test the chat endpoint with concurrent requests."""

import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests

# Test messages to cycle through
TEST_MESSAGES = [
    "I'm feeling really happy today, thank you for asking",
    "I'm struggling with anxiety and worry",
    "This situation makes me so angry",
    "I feel completely hopeless about the future",
    "I'm having a great time with friends",
    "I'm worried about tomorrow's presentation",
    "This is disgusting and unacceptable",
    "I'm afraid of what comes next",
    "I feel neutral about the decision",
    "I'm thrilled with the amazing results",
    "Everything feels broken and sad",
    "I'm absolutely furious right now",
    "I'm panicking about the deadline",
    "That's revolting and wrong",
    "What a glorious moment this is",
]


def send_request(backend_url: str, message: str, conversation_id: str) -> dict:
    """Send a single chat request.

    Args:
        backend_url: URL of the FastAPI backend.
        message: Message to send.
        conversation_id: Conversation ID for tracking.

    Returns:
        Dictionary with timing and status information.
    """
    start = time.time()
    try:
        response = requests.post(
            f"{backend_url}/chat",
            json={
                "text": message,
                "conversation_id": conversation_id,
                "user_id": "load_test_user",
            },
            timeout=60,
        )
        elapsed = int((time.time() - start) * 1000)
        response.raise_for_status()
        return {
            "success": True,
            "elapsed_ms": elapsed,
            "status_code": response.status_code,
        }
    except requests.Timeout:
        return {
            "success": False,
            "elapsed_ms": int((time.time() - start) * 1000),
            "error": "Timeout",
        }
    except Exception as e:
        return {
            "success": False,
            "elapsed_ms": int((time.time() - start) * 1000),
            "error": str(e),
        }


def load_test(backend_url: str, num_requests: int = 20, concurrency: int = 5) -> dict:
    """Run concurrent load test against chat endpoint.

    Args:
        backend_url: URL of the FastAPI backend.
        num_requests: Total number of requests to send.
        concurrency: Maximum concurrent requests.

    Returns:
        Dictionary with load test results.
    """
    print(f"Load Testing Chat Endpoint")
    print("=" * 60)
    print(f"Requests:  {num_requests}")
    print(f"Concurrency: {concurrency}")
    print(f"Backend:   {backend_url}\n")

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

    results = []
    start_time = time.time()
    conversation_id = str(uuid.uuid4())

    print("Sending requests...")
    with ThreadPoolExecutor(max_workers=concurrency) as executor:
        futures = {}
        for i in range(num_requests):
            message = TEST_MESSAGES[i % len(TEST_MESSAGES)]
            future = executor.submit(send_request, backend_url, message, conversation_id)
            futures[future] = i + 1

        for future in as_completed(futures):
            request_num = futures[future]
            try:
                result = future.result()
                results.append(result)

                if result["success"]:
                    print(
                        f"Request {request_num:3d}: {result['elapsed_ms']:5d}ms ✓"
                    )
                else:
                    print(
                        f"Request {request_num:3d}: {result['error']:20s} ✗"
                    )
            except Exception as e:
                print(f"Request {request_num:3d}: Exception - {e} ✗")
                results.append({"success": False, "error": str(e), "elapsed_ms": 0})

    total_time = time.time() - start_time

    print("\n" + "=" * 60)
    print("RESULTS")
    print("=" * 60)

    successful = sum(1 for r in results if r["success"])
    failed = len(results) - successful
    success_rate = successful / len(results) if results else 0

    print(f"\nSuccessful: {successful}/{len(results)} ({success_rate:.1%})")
    print(f"Failed:     {failed}/{len(results)}")
    print(f"Total Time: {total_time:.1f}s")
    print(f"RPS:        {len(results) / total_time:.1f} req/s")

    # Latency analysis
    latencies = [r["elapsed_ms"] for r in results if r["success"]]
    if latencies:
        sorted_latencies = sorted(latencies)
        print(f"\nLatency (ms):")
        print(f"  Min:   {min(latencies):6d} ms")
        print(f"  p50:   {sorted_latencies[int(len(sorted_latencies) * 0.50)]:6d} ms")
        print(f"  p95:   {sorted_latencies[int(len(sorted_latencies) * 0.95)]:6d} ms")
        print(f"  p99:   {sorted_latencies[int(len(sorted_latencies) * 0.99)]:6d} ms")
        print(f"  Max:   {max(latencies):6d} ms")
        print(f"  Mean:  {int(sum(latencies) / len(latencies)):6d} ms")

    # Error breakdown
    if failed > 0:
        print(f"\nErrors:")
        error_counts = {}
        for r in results:
            if not r["success"]:
                error = r.get("error", "Unknown")
                error_counts[error] = error_counts.get(error, 0) + 1

        for error, count in sorted(error_counts.items(), key=lambda x: -x[1]):
            print(f"  {error:30s}: {count:3d}")

    print("\n" + "=" * 60)
    print("✓ Load test complete")

    return {
        "total_requests": len(results),
        "successful": successful,
        "failed": failed,
        "success_rate": round(success_rate, 3),
        "total_time_seconds": round(total_time, 1),
        "rps": round(len(results) / total_time, 2),
        "latency_ms": {
            "min": min(latencies) if latencies else 0,
            "max": max(latencies) if latencies else 0,
            "mean": int(sum(latencies) / len(latencies)) if latencies else 0,
            "p50": sorted_latencies[int(len(sorted_latencies) * 0.50)] if latencies else 0,
            "p95": sorted_latencies[int(len(sorted_latencies) * 0.95)] if latencies else 0,
            "p99": sorted_latencies[int(len(sorted_latencies) * 0.99)] if latencies else 0,
        },
    }


if __name__ == "__main__":
    backend_url = "http://localhost:8000"
    num_requests = 20
    concurrency = 5

    # Parse command-line args
    if len(sys.argv) > 1:
        backend_url = sys.argv[1]
    if len(sys.argv) > 2:
        num_requests = int(sys.argv[2])
    if len(sys.argv) > 3:
        concurrency = int(sys.argv[3])

    load_test(backend_url, num_requests, concurrency)
