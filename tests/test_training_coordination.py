"""Parallele Besitzeranfragen dürfen normale und Labortrainer nicht gemeinsam starten."""
import os
import tempfile
import threading
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from ugin.app import App
from ugin.common import Denied


class CoordinationTests(unittest.TestCase):
    def test_racing_start_requests_are_serialized(self):
        with tempfile.TemporaryDirectory() as temporary:
            app = App(temporary, use_seed=False)
            entered, release = threading.Event(), threading.Event()
            errors = []
            def normal_start():
                entered.set()
                release.wait(3)
                app.learner.thread = SimpleNamespace(is_alive=lambda: True)
            def lab_start():
                try:
                    app.worldlab.start()
                except Denied as exc:
                    errors.append(str(exc))
            with patch.object(app.learner, 'start', side_effect=normal_start):
                normal = threading.Thread(target=lambda: app.handle(os.getuid(), {'op':'learning.start','params':{}}))
                normal.start()
                self.assertTrue(entered.wait(3))
                laboratory = threading.Thread(target=lab_start)
                laboratory.start()
                release.set()
                normal.join(3);laboratory.join(3)
            self.assertFalse(normal.is_alive() or laboratory.is_alive())
            self.assertEqual(len(errors),1)
            self.assertFalse(app.worldlab.busy)
            app.learner.thread = None
            app.close()


if __name__ == '__main__':
    unittest.main()
