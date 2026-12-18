# LangGraph State and Workflow Designer

A Python Researcher → Writer → Reviewer workflow. Ollama is called by each agent node. The graph logs node execution, retries the Writer once when the reviewer score is below 7, and prints the final reviewed report in Markdown.

## Setup

```bash
python -m venv .venv
# macOS/Linux
source .venv/bin/activate
# Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
ollama pull llama3.2
```

Make sure the Ollama app/server is running, then run:

```bash
python main.py --topic "Benefits of renewable energy"
```

To test the graph without downloading a model or starting Ollama:

```bash
python main.py --topic "Benefits of renewable energy" --demo
```

Optional environment variables: `OLLAMA_MODEL` (defaults to `llama3.2`) and `OLLAMA_BASE_URL` (defaults to `http://localhost:11434`).

## Workflow diagram

```mermaid
flowchart LR
    START --> Researcher --> Writer --> Reviewer
    Reviewer -->|score below 7, first review| Writer
    Reviewer -->|score 7+ or second review| END
```

The shared `WorkflowState` contains `topic`, `evidence`, `draft`, `feedback`, `score`, `revision_count`, and `status`, plus `error` and `final_answer` for error reporting and output. Each node returns only the fields it changes.
