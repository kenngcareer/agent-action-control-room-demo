# Agent Action Control Room

A teaching demo for supervising a computer-use AI agent. The app simulates a browser-based operations workflow and evaluates every agent-proposed action before it can execute.

## Demonstrated capabilities

- A LangGraph-controlled action loop: screen state, proposed action, policy decision, simulated execution, and updated state.
- Independent policy enforcement that can allow, require human approval, or block an action.
- Action authorization based on action class, target domain, user role, and data sensitivity.
- Prompt-injection defense that treats webpage content as untrusted data and safely halts the run.
- A reviewable audit timeline and trajectory score, rather than only a final-answer score.
- Optional LangSmith tracing for exploring the run decisions.

The scenarios, browser screens, user identities, and customer records are fictional. This demo does not connect to a real browser, account, website, or data source.

## Run locally

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py --server.address 127.0.0.1 --server.port 8512
```

Open `http://127.0.0.1:8512`.

## Test

```powershell
python -m unittest discover -s tests -v
```
