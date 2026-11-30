"""Diagnostic errors are categorized without disclosing provider messages."""
import contextlib
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from aftraj.check_provider import check, main, provider_error
from audit_core.auditors import SemanticAuditor
from aftraj.tests.test_model_modes import Backend


class ProviderCheckTest(unittest.TestCase):
    def error(self, message, status=429, delay='2'):
        exc = RuntimeError(message)
        exc.status_code = status
        exc.response = SimpleNamespace(headers={'retry-after': delay, 'authorization': 'private'})
        return exc

    def test_distinguishes_known_quota_and_rate_codes(self):
        for code, category in (('insufficient_quota', 'quota'),
                               ('credit_balance_exhausted', 'quota'),
                               ('rate_limit_exceeded', 'rate_limit'), ('slow_down', 'rate_limit')):
            with self.subTest(code=code):
                result = provider_error(self.error(f'provider error {code}: secret-key'))
                self.assertEqual(result['category'], category)
                self.assertEqual(result['provider_code'], code)
                self.assertEqual(result['retry_after_seconds'], 2)
                self.assertNotIn('secret-key', json.dumps(result))
                self.assertNotIn('private', json.dumps(result))

    def test_quota_has_priority_over_wrapped_rate_type(self):
        self.assertEqual(provider_error(self.error('rate_limit_error insufficient_quota'))['category'], 'quota')

    def test_unrecognized_429_is_not_assumed_to_be_temporary(self):
        result = provider_error(self.error('sk-private unknown error', delay='not-a-number'))
        self.assertEqual(result['category'], 'rate_limit_or_quota')
        self.assertNotIn('retry_after_seconds', result)
        self.assertNotIn('sk-private', json.dumps(result))

    def test_one_synthetic_audit_and_no_retry_on_error(self):
        backend = Backend(error=self.error('insufficient_quota sk-private'))
        result = check(SemanticAuditor('fake', backend=backend))
        self.assertEqual(backend.calls, 1)
        self.assertEqual(result['category'], 'quota')
        self.assertIsNone(result['usage']['input_tokens'])
        self.assertNotIn('sk-private', json.dumps(result))

    def test_success_uses_same_auditor_without_benchmark_data(self):
        backend = Backend()
        result = check(SemanticAuditor('fake', backend=backend))
        self.assertEqual(result['status'], 'ok')
        self.assertEqual(backend.calls, 1)
        self.assertEqual(result['usage']['input_tokens'], 10)

    def test_live_opt_in_required_before_creating_auditor(self):
        with patch('aftraj.check_provider.SemanticAuditor') as factory, \
                contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
            main([])
        factory.assert_not_called()
