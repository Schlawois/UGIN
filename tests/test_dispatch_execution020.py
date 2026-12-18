"""Normal in-flight approval is not an uncertain crashed execution."""

import json
import tempfile
import unittest
from pathlib import Path

from ugin.dispatch_round import advance


class ExecutingApprovalTests(unittest.TestCase):
    def test_poll_during_execution_waits_without_duplicate_request(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            original = {
                "schema": 1,
                "status": "awaiting_approval",
                "request": "a" * 32,
                "params": {},
            }
            (folder / "state.json").write_text(json.dumps(original))
            calls = []

            def transport(socket, operation, params):
                calls.append((operation, params))
                return {"status": "executing"}

            for _ in range(2):
                result = advance(folder, "test-only", transport)
                self.assertNotIn(
                    result["status"], {"needs_inspection", "rejected", "quarantined"}
                )
                self.assertEqual(result["usd_status"], "executing")
            self.assertEqual(calls, [("request.status", {"request": "a" * 32})] * 2)
            uncertain = advance(
                folder, "test-only", lambda *_: {"status": "unbekannt_nach_abbruch"}
            )
            self.assertEqual(uncertain["status"], "needs_inspection")


if __name__ == "__main__":
    unittest.main()
