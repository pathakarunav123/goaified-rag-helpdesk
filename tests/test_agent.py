"""Run with: python3 -m unittest discover -s tests  (no FastAPI needed)"""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.agent import HelpdeskAgent, route
from app.retrieval import build_index

DATA = Path(__file__).resolve().parent.parent / "data"


class TestHelpdesk(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.agent = HelpdeskAgent(build_index(DATA))

    def test_leave_question_retrieves_hr_policy(self):
        ans = self.agent.ask("How many casual leaves do I get?")
        self.assertFalse(ans.escalate)
        self.assertIn("hr_policy.md", ans.citations[0])

    def test_password_question_routes_to_it(self):
        ans = self.agent.ask("My account is locked after failed login, how to reset password?")
        self.assertEqual(ans.category, "IT")
        self.assertIn("it_support.md", ans.citations[0])

    def test_unknown_question_escalates_instead_of_guessing(self):
        ans = self.agent.ask("What is the stock price forecast for next quarter?")
        self.assertTrue(ans.escalate)

    def test_router(self):
        self.assertEqual(route("vpn not connecting"), "IT")
        self.assertEqual(route("when is salary credited"), "HR")


if __name__ == "__main__":
    unittest.main()
