"""Basic structural and end-to-end demo checks: python -m unittest."""
import unittest

from main import build_graph


class WorkflowTests(unittest.TestCase):
    def test_graph_compiles_and_reaches_final_state(self):
        graph = build_graph(demo=True)
        result = graph.invoke({
            "topic": "Renewable energy",
            "evidence": "",
            "draft": "",
            "feedback": "",
            "score": 0,
            "revision_count": 0,
            "status": "started",
            "error": "",
            "final_answer": "",
        })
        self.assertEqual(result["status"], "reviewed")
        self.assertTrue(result["final_answer"])
        self.assertEqual(result["revision_count"], 1)

    def test_missing_topic_stops_with_clear_error(self):
        result = build_graph(demo=True).invoke({"topic": ""})
        self.assertEqual(result["status"], "error")
        self.assertIn("Topic is missing", result["error"])


if __name__ == "__main__":
    unittest.main()
