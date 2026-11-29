"""One opt-in synthetic audit to diagnose provider access, without test data.

No retries and no changes to frozen evaluation files. Only allowlisted error
categories and numeric status/Retry-After metadata are printed, never the
provider's raw message, headers, request, response, or credentials.
"""
import argparse
import contextlib
import io
import json
import math
from pathlib import Path
import re

from audit_core import AuditContext, Turn
from audit_core.auditors import SemanticAuditor, SemanticAuditError

QUOTA_CODES = (
    'insufficient_quota', 'credit_balance_exhausted', 'billing_not_active',
    'organization_spend_limit_exceeded', 'organization_usage_limit_exceeded',
)
RATE_CODES = ('rate_limit_exceeded', 'rate_limit_error', 'slow_down')


def provider_error(exc):
    """LiteLLM sometimes keeps the provider code only in its wrapped message."""
    if exc is None:
        return {'category': 'unknown'}
    result = {'exception_type': type(exc).__name__, 'category': 'unknown'}
    status = getattr(exc, 'status_code', None)
    if isinstance(status, int) and 400 <= status <= 599:
        result['http_status'] = status
    # Inspect locally but never return any free-form error text.
    text = str(exc).lower()
    for code in (*QUOTA_CODES, *RATE_CODES):
        if re.search(r'(?<![a-z0-9_])' + re.escape(code) + r'(?![a-z0-9_])', text):
            result.update(provider_code=code, category='quota' if code in QUOTA_CODES else 'rate_limit')
            break
    if result['category'] == 'unknown':
        if status == 429 or type(exc).__name__ == 'RateLimitError':
            result['category'] = 'rate_limit_or_quota'
        elif status in (401, 403):
            result['category'] = 'authentication_or_access'
        elif 'timeout' in type(exc).__name__.lower():
            result['category'] = 'timeout'
        elif isinstance(status, int) and status >= 500:
            result['category'] = 'provider_server_error'
    headers = getattr(getattr(exc, 'response', None), 'headers', {}) or {}
    try:
        delay = float(headers.get('retry-after', ''))
        if math.isfinite(delay) and delay >= 0:
            result['retry_after_seconds'] = delay
    except (TypeError, ValueError):
        pass
    return result


def check(auditor):
    # SDK console output is not a safe source of shareable diagnostics.
    with contextlib.redirect_stdout(io.StringIO()), contextlib.redirect_stderr(io.StringIO()):
        try:
            verdict = auditor.audit(
                [], Turn(kind='agent', role='assistant', content='2 + 2 = 4.'), [],
                AuditContext(domain='diagnostic', task='What is 2 + 2?'),
            )
        except SemanticAuditError as exc:
            return {'status': 'error', 'audit_error': exc.kind,
                    **provider_error(exc.__cause__),
                    'usage': {key: exc.details.get(key) for key in
                              ('model_calls', 'input_tokens', 'output_tokens', 'latency_ms')}}
    return {'status': 'ok', 'decision': verdict.decision,
            'usage': {key: verdict.details.get(key) for key in
                      ('model_calls', 'input_tokens', 'output_tokens', 'latency_ms')}}


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--live', action='store_true', help='Make exactly one paid synthetic audit request')
    parser.add_argument('--model', default='openai/gpt-4.1-mini')
    parser.add_argument('--env-file', type=Path)
    args = parser.parse_args(argv)
    if not args.live:
        parser.error('Pass --live to make one synthetic model request')
    if args.env_file is not None:
        if not args.env_file.is_file():
            parser.error('--env-file must name an existing local file')
        from dotenv import load_dotenv
        load_dotenv(args.env_file, override=False)
    result = check(SemanticAuditor(args.model, max_tokens=512, timeout=30))
    print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    raise SystemExit(0 if main()['status'] == 'ok' else 1)
