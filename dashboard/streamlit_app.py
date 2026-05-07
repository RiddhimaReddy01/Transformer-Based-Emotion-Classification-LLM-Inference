"""Streamlit dashboard for Emotion-AI Platform monitoring."""

import os
import uuid

import plotly.graph_objects as go
import plotly.express as px
import requests
import streamlit as st

# Configuration
BACKEND_URL = os.getenv("BACKEND_URL", "http://localhost:8000")
st.set_page_config(page_title="Emotion-AI Dashboard", layout="wide")

# Session state initialization
if "conversation_id" not in st.session_state:
    st.session_state.conversation_id = str(uuid.uuid4())
if "user_id" not in st.session_state:
    st.session_state.user_id = "demo_user"


def fetch_health() -> bool:
    """Check if backend is accessible."""
    try:
        response = requests.get(f"{BACKEND_URL}/health", timeout=2)
        return response.status_code == 200
    except Exception:
        return False


def send_chat_message(text: str) -> dict:
    """Send message to chat endpoint and return response + metadata."""
    try:
        response = requests.post(
            f"{BACKEND_URL}/chat",
            json={
                "text": text,
                "conversation_id": st.session_state.conversation_id,
                "user_id": st.session_state.user_id,
            },
            timeout=60,
        )
        response.raise_for_status()
        data = response.json()
        return {
            "success": True,
            "response": data.get("response", {}),
            "trace": data.get("trace", {}),
        }
    except Exception as e:
        return {"success": False, "error": str(e)}


def fetch_conversation_timeline(conversation_id: str) -> dict:
    """Fetch full conversation history and trajectory."""
    try:
        response = requests.get(
            f"{BACKEND_URL}/conversation/{conversation_id}/timeline",
            timeout=5,
        )
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"success": False, "error": str(e)}


def fetch_metrics_summary() -> dict:
    """Fetch aggregated system metrics."""
    try:
        response = requests.get(f"{BACKEND_URL}/metrics/summary", timeout=5)
        response.raise_for_status()
        return response.json()
    except Exception as e:
        return {"success": False, "error": str(e)}


def render_live_chat():
    """Render live chat interface."""
    st.header("💬 Live Chat")

    # Conversation settings
    col1, col2 = st.columns(2)
    with col1:
        st.session_state.conversation_id = st.text_input(
            "Conversation ID",
            value=st.session_state.conversation_id,
            help="Unique identifier for this conversation thread",
        )
    with col2:
        st.session_state.user_id = st.text_input(
            "User ID",
            value=st.session_state.user_id,
            help="User identifier for tracking",
        )

    # Chat input
    user_message = st.text_area(
        "Your message:",
        placeholder="Share your thoughts or feelings...",
        height=100,
    )

    if st.button("Send", key="send_button", type="primary"):
        if not user_message.strip():
            st.warning("Please enter a message")
        else:
            with st.spinner("Processing..."):
                result = send_chat_message(user_message)

            if result["success"]:
                response_data = result["response"]
                trace_data = result["trace"]

                # Display response
                st.success("Response generated")
                st.markdown("**Response:**")
                st.write(response_data.get("response_text", "No response"))

                # Metadata columns
                col1, col2, col3 = st.columns(3)
                with col1:
                    st.metric(
                        "Dominant Emotion",
                        trace_data.get("dominant_emotion", "N/A"),
                    )
                with col2:
                    st.metric(
                        "Emotion Confidence",
                        f"{trace_data.get('emotion_confidence', 0):.2%}",
                    )
                with col3:
                    st.metric(
                        "Risk Level",
                        trace_data.get("risk_level", "N/A"),
                    )

                # Detailed trace info
                with st.expander("📊 Trace Details"):
                    col1, col2, col3, col4 = st.columns(4)
                    with col1:
                        st.metric(
                            "Intensity",
                            f"{trace_data.get('intensity', 0):.2f}",
                        )
                    with col2:
                        st.metric(
                            "Model Used",
                            trace_data.get("model_used", "N/A"),
                        )
                    with col3:
                        st.metric(
                            "Safety Check",
                            "✓ Passed" if not trace_data.get("safety_intervention", False) else "⚠ Intervened",
                        )
                    with col4:
                        st.metric(
                            "Cost",
                            f"${trace_data.get('estimated_cost_usd', 0):.6f}",
                        )

                    # Latency breakdown
                    st.markdown("**Latency Breakdown (ms):**")
                    latency_cols = st.columns(5)
                    latencies = {
                        "Emotion": trace_data.get("emotion_latency_ms", 0),
                        "Memory": trace_data.get("memory_latency_ms", 0),
                        "Routing": trace_data.get("routing_latency_ms", 0),
                        "LLM": trace_data.get("llm_latency_ms", 0),
                        "Total": trace_data.get("total_latency_ms", 0),
                    }
                    for i, (stage, latency) in enumerate(latencies.items()):
                        with latency_cols[i]:
                            st.metric(stage, latency)
            else:
                st.error(f"Failed to get response: {result.get('error', 'Unknown error')}")


def render_emotion_timeline():
    """Render emotion trajectory visualization."""
    st.header("📈 Emotion Timeline")

    conversation_id = st.text_input(
        "Enter Conversation ID to view timeline",
        value=st.session_state.conversation_id,
        key="timeline_conv_id",
    )

    if st.button("Load Timeline", key="load_timeline_button"):
        with st.spinner("Fetching conversation history..."):
            timeline_data = fetch_conversation_timeline(conversation_id)

        if "success" in timeline_data and not timeline_data["success"]:
            st.error(f"Failed to load timeline: {timeline_data.get('error', 'Unknown error')}")
        elif not timeline_data.get("turns", []):
            st.info("No conversation history found for this ID")
        else:
            turns = timeline_data.get("turns", [])

            # Extract emotions and intensities
            emotions = [turn.get("emotion", "unknown") for turn in turns]
            intensities = [turn.get("intensity", 0) for turn in turns]
            indices = list(range(len(emotions)))

            # Create line chart
            fig = go.Figure()
            fig.add_trace(
                go.Scatter(
                    x=indices,
                    y=intensities,
                    mode="lines+markers",
                    name="Intensity",
                    fill="tozeroy",
                    hovertemplate="<b>Turn %{x}</b><br>Emotion: %{customdata}<br>Intensity: %{y:.2f}<extra></extra>",
                    customdata=emotions,
                )
            )
            fig.update_layout(
                title="Emotional Intensity Over Time",
                xaxis_title="Conversation Turn",
                yaxis_title="Intensity Score (0-1)",
                hovermode="x unified",
                height=400,
            )
            st.plotly_chart(fig, use_container_width=True)

            # Trajectory summary
            trajectory = timeline_data.get("trajectory", {})
            col1, col2, col3, col4 = st.columns(4)
            with col1:
                st.metric(
                    "Last 5 Emotions",
                    ", ".join(trajectory.get("last_5_emotions", [])),
                )
            with col2:
                st.metric(
                    "Drift Direction",
                    trajectory.get("drift_direction", "N/A"),
                )
            with col3:
                st.metric(
                    "Avg Intensity",
                    f"{trajectory.get('average_intensity', 0):.2f}",
                )
            with col4:
                turn_count = len(turns)
                st.metric("Total Turns", turn_count)


def render_system_metrics():
    """Render system metrics and aggregated analytics."""
    st.header("📊 System Metrics")

    if st.button("Refresh Metrics", key="refresh_metrics_button", type="primary"):
        st.session_state.metrics_refreshed = True

    with st.spinner("Loading metrics..."):
        metrics = fetch_metrics_summary()

    if "success" in metrics and not metrics["success"]:
        st.error(f"Failed to load metrics: {metrics.get('error', 'Unknown error')}")
        return

    # Top-level KPIs
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric(
            "Total Requests",
            metrics.get("total_requests", 0),
        )
    with col2:
        st.metric(
            "Total Cost",
            f"${metrics.get('total_cost_usd', 0):.6f}",
        )
    with col3:
        st.metric(
            "Avg Cost/Request",
            f"${metrics.get('avg_cost_per_request', 0):.6f}",
        )
    with col4:
        safety_rate = metrics.get("safety_fallback_rate", 0)
        st.metric(
            "Safety Fallback Rate",
            f"{safety_rate:.1%}",
        )

    # Charts - two rows
    st.markdown("---")
    st.subheader("Distributions")

    col1, col2 = st.columns(2)

    # Emotion distribution pie chart
    with col1:
        emotion_dist = metrics.get("emotion_distribution", {})
        if emotion_dist:
            fig = px.pie(
                values=list(emotion_dist.values()),
                names=list(emotion_dist.keys()),
                title="Emotion Distribution",
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No emotion data yet")

    # Risk distribution pie chart
    with col2:
        risk_dist = metrics.get("risk_distribution", {})
        if risk_dist:
            fig = px.pie(
                values=list(risk_dist.values()),
                names=list(risk_dist.keys()),
                title="Risk Level Distribution",
                color_discrete_map={
                    "crisis": "#d62728",
                    "high": "#ff7f0e",
                    "medium": "#ffbb78",
                    "low": "#2ca02c",
                },
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No risk data yet")

    st.markdown("---")
    col1, col2 = st.columns(2)

    # Route frequency bar chart
    with col1:
        route_freq = metrics.get("route_frequency", {})
        if route_freq:
            fig = px.bar(
                x=list(route_freq.keys()),
                y=list(route_freq.values()),
                title="Model Route Frequency",
                labels={"x": "Model", "y": "Frequency"},
            )
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No routing data yet")

    # Latency stats
    with col2:
        latency_stats = metrics.get("latency_stats", {})
        if latency_stats and "total_ms" in latency_stats:
            total_latency = latency_stats["total_ms"]
            fig = go.Figure()
            fig.add_trace(
                go.Bar(
                    name="Total Latency (ms)",
                    x=["p50", "p95", "p99"],
                    y=[
                        total_latency.get("p50", 0),
                        total_latency.get("p95", 0),
                        total_latency.get("p99", 0),
                    ],
                    marker_color="lightblue",
                )
            )
            fig.update_layout(title="Total Latency Percentiles", showlegend=False)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No latency data yet")


# Main sidebar navigation
st.sidebar.title("Emotion-AI Dashboard")
st.sidebar.markdown("---")

# Health status
health_status = fetch_health()
health_icon = "✅" if health_status else "❌"
st.sidebar.markdown(f"**Backend Status:** {health_icon}")

if not health_status:
    st.warning(f"⚠️ Cannot connect to backend at {BACKEND_URL}")

# Navigation tabs
selected_tab = st.sidebar.radio(
    "Navigate to:",
    ["Live Chat", "Emotion Timeline", "System Metrics"],
)

st.sidebar.markdown("---")
st.sidebar.markdown(f"**Backend URL:** {BACKEND_URL}")
st.sidebar.markdown(f"**Conversation ID:** `{st.session_state.conversation_id[:8]}...`")

# Render selected tab
if selected_tab == "Live Chat":
    render_live_chat()
elif selected_tab == "Emotion Timeline":
    render_emotion_timeline()
elif selected_tab == "System Metrics":
    render_system_metrics()
