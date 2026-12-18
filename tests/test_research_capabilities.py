import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from ugin.common import Denied
from ugin.research_capabilities import ResearchCapabilities
from ugin.security import USD


class ResearchCapabilityTests(unittest.TestCase):
    def test_exact_owner_url_and_links_only(self):
        caps = ResearchCapabilities()
        ticket = caps.create('Quelle: https://example.org/ | öffentliche Frage')
        caps.authorize(ticket, 'https://example.org/')
        with self.assertRaises(Denied):
            caps.authorize(ticket, 'https://example.org/?secret=private')
        caps.add_links(ticket, {'url': 'https://example.org/', 'links': ['https://example.org/source']})
        caps.authorize(ticket, 'https://example.org/source')
        caps.close(ticket)
        with self.assertRaises(Denied):
            caps.authorize(ticket, 'https://example.org/')

    def test_expiry_and_read_budget(self):
        caps = ResearchCapabilities()
        ticket = caps.create('Quelle: https://example.org/ | Frage')
        for _ in range(16):
            caps.authorize(ticket, 'https://example.org/')
        with self.assertRaises(Denied):
            caps.authorize(ticket, 'https://example.org/')
        ticket = caps.create('Quelle: https://example.org/ | Frage')
        with patch('ugin.research_capabilities.time.monotonic', return_value=float('inf')):
            with self.assertRaises(Denied):
                caps.authorize(ticket, 'https://example.org/')

    def test_model_cannot_issue_owner_intent(self):
        with tempfile.TemporaryDirectory() as root:
            config = Path(__file__).resolve().parent.parent / 'config'
            service = USD(root, config, brain_uid=10001, admin_uid=0, suu_socket='none', owner_uid=20002)
            try:
                with patch.object(service, 'healthy', return_value={'integrity': True}):
                    message = {'v': 1, 'id': 'model', 'op': 'research.intent', 'params': {'text': 'Recherche: Physik'}}
                    with self.assertRaises(Denied):
                        service.handle(10001, message)
                    message['id'] = 'owner'
                    self.assertIn('ticket', service.handle(20002, message))
            finally:
                service.approvals.db.close()


if __name__ == '__main__':
    unittest.main()
