"""LangGraph Researcher -> Writer -> Reviewer workflow using a local Ollama model.

Run: python main.py --topic "Benefits of renewable energy"
Offline demo: python main.py --topic "Benefits of renewable energy" --demo
"""
from __future__ import annotations

import argparse
import logging
import os
from typing import Any, TypedDict

from langgraph.graph import END, START, StateGraph


logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
)
LOG = logging.getLogger("research-workflow")


class WorkflowState(TypedDict, total=False):
    topic: str
    evidence: str
    draft: str
    feedback: str
    score: int
    revision_count: int
    status: str
    error: str
    final_answer: str


def _model_text(prompt: str, *, demo: bool = False) -> str:
    """Call Ollama, or return simple deterministic text in demo mode."""
    if demo:
        return (
            "Demo response (replace with Ollama output):\n"
            + prompt.split("\n", 1)[-1][:700]
        )
    try:
        from langchain_ollama import ChatOllama

        model_name = os.getenv("OLLAMA_MODEL", "llama3.2")
        base_url = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
        response = ChatOllama(model=model_name, base_url=base_url).invoke(prompt)
        content = response.content
        if isinstance(content, str):
            return content.strip()
        # Some chat models return a list of text/content blocks.
        return "\n".join(
            str(block.get("text", "")) if isinstance(block, dict) else str(block)
            for block in content
        ).strip()
    except Exception as exc:
        raise RuntimeError(
            "Could not connect to Ollama or load its model. Start Ollama, run "
            "`ollama pull llama3.2`, or use --demo. Details: " + str(exc)
        ) from exc


def _record(node: str, update: dict[str, Any]) -> dict[str, Any]:
    """Log node status and return only the keys this node updates."""
    LOG.info("node=%s status=%s", node, update.get("status", "updated"))
    return update


def build_graph(*, demo: bool = False):
    def researcher(state: WorkflowState) -> dict[str, Any]:
        topic = state.get("topic", "").strip()
        if not topic:
            return _record("researcher", {
                "status": "error", "error": "Topic is missing. Supply a non-empty topic."
            })
        try:
            evidence = _model_text(
                "You are a careful research assistant. Provide concise factual notes "
                "and identify uncertainty. Do not invent citations.\n"
                f"Topic: {topic}", demo=demo,
            )
            return _record("researcher", {"evidence": evidence, "status": "researched"})
        except RuntimeError as exc:
            return _record("researcher", {"status": "error", "error": str(exc)})

    def writer(state: WorkflowState) -> dict[str, Any]:
        try:
            draft = _model_text(
                "Write a clear, organized report based only on the research notes. "
                "Use a title and concise sections.\n"
                f"Topic: {state.get('topic', '')}\n"
                f"Research notes: {state.get('evidence', '')}\n"
                f"Previous reviewer feedback: {state.get('feedback', 'None')}", demo=demo,
            )
            return _record("writer", {"draft": draft, "status": "written"})
        except RuntimeError as exc:
            return _record("writer", {"status": "error", "error": str(exc)})

    def reviewer(state: WorkflowState) -> dict[str, Any]:
        try:
            review = _model_text(
                "Review the report for relevance, clarity, factual support, and completeness. "
                "Return exactly this structure:\nSCORE: <integer 1-10>\nFEEDBACK: <brief comments>\n"
                f"Topic: {state.get('topic', '')}\nReport:\n{state.get('draft', '')}", demo=demo,
            )
            score = 8 if demo else _extract_score(review)
            feedback = review if demo else review.split("FEEDBACK:", 1)[-1].strip()
            revisions = state.get("revision_count", 0) + 1
            answer = state.get("draft", "") if score >= 7 or revisions >= 2 else ""
            status = "reviewed" if answer else "revision_requested"
            changes: dict[str, Any] = {
                "feedback": feedback,
                "score": score,
                "revision_count": revisions,
                "status": status,
            }
            if answer:
                changes["final_answer"] = answer
            return _record("reviewer", changes)
        except (RuntimeError, ValueError) as exc:
            return _record("reviewer", {"status": "error", "error": str(exc)})

    def after_researcher(state: WorkflowState) -> str:
        return "finish" if state.get("status") == "error" else "continue"

    def after_writer(state: WorkflowState) -> str:
        return "finish" if state.get("status") == "error" else "continue"

    def after_reviewer(state: WorkflowState) -> str:
        if state.get("status") == "error":
            return "finish"
        if state.get("score", 0) < 7 and state.get("revision_count", 0) < 2:
            return "revise"
        return "finish"

    graph = StateGraph(WorkflowState)
    graph.add_node("researcher", researcher)
    graph.add_node("writer", writer)
    graph.add_node("reviewer", reviewer)
    graph.add_edge(START, "researcher")
    graph.add_conditional_edges(
        "researcher", after_researcher, {"continue": "writer", "finish": END}
    )
    graph.add_conditional_edges(
        "writer", after_writer, {"continue": "reviewer", "finish": END}
    )
    graph.add_conditional_edges(
        "reviewer", after_reviewer, {"revise": "writer", "finish": END}
    )
    return graph.compile()


def _extract_score(text: str) -> int:
    for line in text.splitlines():
        if line.strip().upper().startswith("SCORE:"):
            digits = "".join(char for char in line.split(":", 1)[1] if char.isdigit())
            if digits:
                return max(1, min(10, int(digits)))
    raise ValueError("Reviewer response did not include a SCORE: 1-10 line.")


def main() -> int:
    parser = argparse.ArgumentParser(description="Researcher-Writer-Reviewer LangGraph")
    parser.add_argument("--topic", required=True, help="Topic for the report")
    parser.add_argument("--demo", action="store_true", help="Run without Ollama")
    args = parser.parse_args()

    app = build_graph(demo=args.demo)
    initial: WorkflowState = {
        "topic": args.topic,
        "evidence": "",
        "draft": "",
        "feedback": "",
        "score": 0,
        "revision_count": 0,
        "status": "started",
        "error": "",
        "final_answer": "",
    }
    result = app.invoke(initial)

    print("\n## Workflow result")
    print(f"Status: {result.get('status', 'unknown')}")
    if result.get("error"):
        print(f"Error: {result['error']}")
        return 1
    print(f"Reviewer score: {result.get('score', 'n/a')}/10")
    print(f"Revision count: {result.get('revision_count', 0)}")
    print("\n## Final reviewed report\n")
    print(result.get("final_answer") or result.get("draft", "No report generated."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
