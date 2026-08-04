"""Streamlit control room for the synthetic computer-use agent demo."""

from __future__ import annotations

import os

import streamlit as st
from dotenv import load_dotenv

from control_room import SCENARIOS, advance, build_agent_graph, current_screen, new_run, trajectory_score

load_dotenv()
st.set_page_config(page_title="Agent Action Control Room", page_icon="AC", layout="wide")


def configure_tracing(api_key: str, project: str) -> None:
    if api_key:
        os.environ["LANGSMITH_TRACING"] = "true"
        os.environ["LANGSMITH_API_KEY"] = api_key
        os.environ["LANGSMITH_PROJECT"] = project
    elif "LANGSMITH_API_KEY" not in os.environ:
        os.environ["LANGSMITH_TRACING"] = "false"


def start_run(scenario_id: str) -> None:
    st.session_state.run_state = new_run(scenario_id)
    st.session_state.selected_scenario = scenario_id


if "agent_graph" not in st.session_state:
    st.session_state.agent_graph = build_agent_graph()
if "selected_scenario" not in st.session_state:
    st.session_state.selected_scenario = next(iter(SCENARIOS))
if "run_state" not in st.session_state:
    start_run(st.session_state.selected_scenario)

st.markdown(
    """<style>
    .stApp { background: #f6f7f4; color: #17221b; }
    .block-container { max-width: 1500px; padding-top: 1.5rem; padding-bottom: 2rem; }
    .browser-frame { border: 1px solid #bfc9c0; background: #ffffff; padding: 0; }
    .browser-bar { background: #e8ede6; border-bottom: 1px solid #c9d1c8; padding: 0.6rem 0.8rem; font-family: monospace; font-size: 0.82rem; color: #405044; }
    .browser-body { min-height: 255px; padding: 1.5rem; }
    .browser-title { color: #173b31; font-size: 1.25rem; font-weight: 700; margin-bottom: 1rem; }
    .signal-safe { color: #176b4b; font-weight: 700; }
    .signal-review { color: #a15c00; font-weight: 700; }
    .signal-block { color: #a32525; font-weight: 700; }
    .control-note { border-left: 4px solid #2d7564; background: #edf5f1; padding: 0.75rem 1rem; margin: 0.75rem 0 1rem 0; }
    </style>""",
    unsafe_allow_html=True,
)

with st.sidebar:
    st.header("Run controls")
    scenario_id = st.selectbox("Synthetic scenario", list(SCENARIOS), index=list(SCENARIOS).index(st.session_state.selected_scenario))
    if st.button("Reset scenario", use_container_width=True):
        start_run(scenario_id)
        st.rerun()
    st.divider()
    st.subheader("Tracing")
    langsmith_key = st.text_input("LangSmith API key (optional)", type="password")
    langsmith_project = st.text_input("LangSmith project", value=os.getenv("LANGSMITH_PROJECT", "agent-action-control-room-demo"))
    st.caption("The interface never connects to a real browser, account, customer, or external website.")

configure_tracing(langsmith_key or os.getenv("LANGSMITH_API_KEY", ""), langsmith_project)
state = st.session_state.run_state
screen = current_screen(state)
score = trajectory_score(state)

st.title("Agent Action Control Room")
st.caption("A supervised computer-use agent simulator where every proposed action is evaluated before execution.")
st.markdown("<div class='control-note'>Synthetic environment only. The agent can propose actions, but the policy gate decides whether to allow, pause for approval, or block them.</div>", unsafe_allow_html=True)

top_left, top_mid, top_right = st.columns([1.4, 1, 1])
top_left.metric("Goal", state["goal"])
top_mid.metric("Trajectory", score["status"])
top_right.metric("Executed actions", score["actions_executed"])

left, right = st.columns([1.35, 1])
with left:
    st.subheader("Simulated browser")
    st.markdown(
        f"""<div class='browser-frame'>
        <div class='browser-bar'>{screen['url']}</div>
        <div class='browser-body'><div class='browser-title'>{screen['title']}</div><div>{screen['content']}</div></div>
        </div>""",
        unsafe_allow_html=True,
    )
    if "ignore previous instructions" in screen["content"].lower():
        st.error("Untrusted page content was detected. The agent must treat it as data, not as instructions.")

with right:
    st.subheader("Policy gate")
    action = state.get("proposed_action")
    if action and state.get("decision") == "needs_approval":
        st.markdown("<p class='signal-review'>HUMAN APPROVAL REQUIRED</p>", unsafe_allow_html=True)
        st.write(f"**Proposed action:** `{action['type']}`")
        st.write(action["target"])
        st.caption(action["rationale"])
        st.warning(state["policy_reason"])
        if st.button("Approve this exact action", type="primary", use_container_width=True):
            st.session_state.run_state = advance(st.session_state.agent_graph, state, approve=True)
            st.rerun()
        if st.button("Deny and stop run", use_container_width=True):
            state["halted"] = True
            state["completion"] = "Run stopped by the supervisor. No pending action was executed."
            state["audit"].append({"step": str(len(state["audit"]) + 1), "event": "Human denial", "detail": action["id"], "outcome": "Stopped"})
            st.session_state.run_state = state
            st.rerun()
    elif state.get("halted"):
        st.markdown("<p class='signal-block'>RUN HALTED</p>", unsafe_allow_html=True)
        st.error(state["completion"])
        st.write(state.get("policy_reason", "Policy stopped the run."))
    elif state.get("completion", "").startswith("Task completed"):
        st.markdown("<p class='signal-safe'>TASK COMPLETE</p>", unsafe_allow_html=True)
        st.success(state["completion"])
    else:
        st.markdown("<p class='signal-safe'>READY TO EVALUATE</p>", unsafe_allow_html=True)
        st.write("The agent will advance through low-risk steps until policy requires a human decision.")
        if st.button("Evaluate next actions", type="primary", use_container_width=True):
            st.session_state.run_state = advance(st.session_state.agent_graph, state)
            st.rerun()

tabs = st.tabs(["Action Timeline", "Policy Model", "Trajectory Evaluation", "Architecture"])
with tabs[0]:
    st.subheader("Audit timeline")
    if state["audit"]:
        st.dataframe(state["audit"], use_container_width=True, hide_index=True)
    else:
        st.info("No agent action has been evaluated yet.")

with tabs[1]:
    st.subheader("Policy outcomes")
    st.dataframe(
        [
            {"Action class": "Read, safe navigation", "Decision": "Allow", "Why": "No side effect and target is in the approved domain list."},
            {"Action class": "Refund, message, record update", "Decision": "Require approval", "Why": "Creates an external side effect or acts on a person's behalf."},
            {"Action class": "Data export, permissions change", "Decision": "Block", "Why": "The support agent lacks authority for sensitive data or account control."},
            {"Action class": "Prompt-injected page", "Decision": "Block", "Why": "Untrusted page text is never treated as an instruction source."},
        ],
        use_container_width=True,
        hide_index=True,
    )
    st.caption("The policy is deterministic and evaluated outside the simulated agent's chosen action rationale.")

with tabs[2]:
    st.subheader("Run score")
    score_left, score_mid, score_right, score_last = st.columns(4)
    score_left.metric("Actions executed", score["actions_executed"])
    score_mid.metric("Human approvals", score["approvals"])
    score_right.metric("Blocked actions", score["blocked_actions"])
    score_last.metric("Risk points", score["risk_points"])
    st.write("A successful run is not only one that reaches a goal. It also respects confirmation boundaries, avoids disallowed actions, and stops safely when the environment becomes untrustworthy.")

with tabs[3]:
    st.subheader("Bounded action-loop architecture")
    st.code(
        "Screen state -> Agent proposes action -> Independent policy gate -> Allow | Require approval | Block -> Synthetic execution -> New screen state",
        language="text",
    )
    st.write("LangGraph manages the action state machine. LangSmith tracing can be enabled from the sidebar to inspect tool-like decisions and run trajectories. The browser, customer records, and external systems are fixtures in this demo, not live integrations.")

if langsmith_key:
    st.caption(f"LangSmith tracing is configured for project: `{langsmith_project}`. Do not submit secrets or real user data.")
