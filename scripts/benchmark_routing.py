"""Benchmark routing efficiency: compare actual cost vs always-large-model cost."""

import requests

# Groq pricing (as of 2024)
GROQ_PRICING = {
    "llama3-8b-8192": {"input": 0.02, "output": 0.02},  # per 1M tokens
    "llama-3.1-70b-versatile": {"input": 0.59, "output": 0.79},  # per 1M tokens
    "safe_template": {"input": 0.0, "output": 0.0},  # free
}


def benchmark_routing(backend_url: str = "http://localhost:8000") -> dict:
    """Compare actual routing cost vs hypothetical always-70b cost.

    Args:
        backend_url: URL of the FastAPI backend.

    Returns:
        Dictionary with cost analysis.
    """
    print("Benchmarking Routing Efficiency")
    print("=" * 60)

    # Fetch metrics
    try:
        response = requests.get(f"{backend_url}/metrics/summary", timeout=5)
        response.raise_for_status()
        metrics = response.json()
    except Exception as e:
        print(f"✗ Failed to fetch metrics: {e}")
        return {}

    total_requests = metrics.get("total_requests", 0)
    if total_requests == 0:
        print("No requests recorded yet. Run some requests and try again.")
        return {}

    actual_cost = metrics.get("total_cost_usd", 0.0)
    route_frequency = metrics.get("route_frequency", {})

    print(f"Total requests analyzed: {total_requests}\n")
    print("Route Distribution:")
    print("-" * 60)

    # Estimate what the cost would be with always-70b
    avg_tokens_per_request = 500  # Estimate
    always_70b_cost = (
        total_requests
        * avg_tokens_per_request
        * (GROQ_PRICING["llama-3.1-70b-versatile"]["input"] / 1_000_000)
    )

    for model, freq in route_frequency.items():
        count = int(freq * total_requests)
        print(f"  {model:30s}: {freq:.1%} ({count:3d} requests)")

    print("\n" + "=" * 60)
    print("Cost Analysis")
    print("=" * 60)

    # Show actual cost breakdown
    risk_dist = metrics.get("risk_distribution", {})
    print(f"\nActual Cost:             ${actual_cost:.6f}")
    print(f"Hypothetical (Always 70b): ${always_70b_cost:.6f}")

    savings = always_70b_cost - actual_cost
    savings_pct = (savings / always_70b_cost * 100) if always_70b_cost > 0 else 0
    print(f"Savings:                 ${savings:.6f} ({savings_pct:.1f}%)")

    print("\nRisk-Based Routing Benefits:")
    print("-" * 60)

    template_count = int(
        (risk_dist.get("crisis", 0) + risk_dist.get("high", 0)) * total_requests
    )
    small_model_count = int(
        (risk_dist.get("medium", 0) + risk_dist.get("low", 0))
        * total_requests
        * 0.7  # Assume 70% routed to 8b
    )

    print(f"Template (free):         {template_count:3d} requests")
    print(f"Small model (8b):        {small_model_count:3d} requests")
    print(f"Large model (70b):       {total_requests - template_count - small_model_count:3d} requests")

    print("\n" + "=" * 60)
    print(f"✓ Routing efficiency benchmark complete")
    print(f"✓ Smart routing saved ${savings:.6f} ({savings_pct:.1f}%)")

    return {
        "total_requests": total_requests,
        "actual_cost": round(actual_cost, 6),
        "always_70b_cost": round(always_70b_cost, 6),
        "savings": round(savings, 6),
        "savings_percentage": round(savings_pct, 1),
        "route_distribution": route_frequency,
    }


if __name__ == "__main__":
    import sys

    backend_url = "http://localhost:8000"
    if len(sys.argv) > 1:
        backend_url = sys.argv[1]

    benchmark_routing(backend_url)
