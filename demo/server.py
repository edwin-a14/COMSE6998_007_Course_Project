"""Serve the live auditing demo on localhost.

    uv run --no-project --python 3.12 --with-requirements aftraj/requirements-model.txt \
        python -m demo.server --env-file ../tau2-bench/.env

Then open http://127.0.0.1:8000. Model-based modes make paid requests to the
audit model; credentials are read on the server and never sent to the page.
"""
from __future__ import annotations

import argparse
import json
import mimetypes
import os
import shutil
import subprocess
import threading
import webbrowser
from collections import deque
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from aftraj.data import DEFAULT_DATA_DIR
from demo.core import DEFAULT_MODEL, MAX_TOKENS, MODE_KEYS, MODES, RETAIL_CHECKPOINT, RETAIL_FAULTS, RETAIL_ID, \
    RETAIL_RETRIES, RETAIL_TASK_ID, SHARED_MODE, SHOWCASE, TIMEOUT, build_auditor, load_showcase, retail_view, \
    run_events, trajectory_view

DEMO = Path(__file__).resolve().parent
STATIC = DEMO / 'static'
DEFAULT_TAU2_DIR = DEMO.parent.parent / 'tau2-bench'
EVENT_PREFIX = '@@demo '


def retail_command(mode, retries, model, fault='wrong_order'):
    """The tau2-side runner, started inside the tau2-bench environment."""
    return [shutil.which('uv') or 'uv', 'run', '--no-sync', 'python', '-B', str(DEMO / 'retail_live.py'),
            '--checkpoint', str(RETAIL_CHECKPOINT), '--task-id', RETAIL_TASK_ID,
            '--mode', SHARED_MODE[mode], '--retries', str(retries), '--fault', fault, '--model', model]


def make_handler(trajectories, views, model, model_ready, retail=None):
    """retail: None when the τ²-retail episode is unavailable, else {'tau2_dir': Path}."""
    class Handler(BaseHTTPRequestHandler):
        server_version = 'AuditDemo/1'

        def log_message(self, fmt, *args):  # keep the console readable during a demo
            if not str(args[0]).startswith('GET /api/run'):
                return
            super().log_message(fmt, *args)

        def _json(self, payload, status=HTTPStatus.OK):
            body = json.dumps(payload).encode('utf-8')
            self.send_response(status)
            self.send_header('Content-Type', 'application/json; charset=utf-8')
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def _static(self, name):
            path = (STATIC / name).resolve()
            if STATIC not in path.parents or not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            body = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', (mimetypes.guess_type(path.name)[0] or 'application/octet-stream')
                             + ('; charset=utf-8' if path.suffix in ('.html', '.css', '.js') else ''))
            self.send_header('Content-Length', str(len(body)))
            self.send_header('Cache-Control', 'no-store')
            self.end_headers()
            self.wfile.write(body)

        def _start_stream(self):
            self.send_response(HTTPStatus.OK)
            self.send_header('Content-Type', 'text/event-stream; charset=utf-8')
            self.send_header('Cache-Control', 'no-store')
            self.send_header('Connection', 'close')
            self.end_headers()

            def send(event):
                self.wfile.write(f'data: {json.dumps(event)}\n\n'.encode('utf-8'))
                self.wfile.flush()
            return send

        def _stream_retail(self, mode, retries, fault):
            send = self._start_stream()
            if retail is None or not model_ready:
                # Every mode needs a model here: even the no-audit control runs the agent and user simulator.
                send({'type': 'error', 'kind': 'not_configured',
                      'message': 'The τ²-retail episode needs ../tau2-bench, uv and model credentials (--env-file).'})
                return
            env = {**os.environ, 'PYTHONUTF8': '1', 'PYTHONUNBUFFERED': '1'}
            process = subprocess.Popen(retail_command(mode, retries, model, fault), cwd=retail['tau2_dir'], env=env,
                                       stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                       text=True, encoding='utf-8', errors='replace')
            tail, finished = deque(maxlen=12), False
            try:
                for line in process.stdout:
                    if line.startswith(EVENT_PREFIX):
                        event = json.loads(line[len(EVENT_PREFIX):])
                        finished = finished or event['type'] in ('done', 'error')
                        send(event)
                    elif line.strip():
                        tail.append(line.strip())
                process.wait()
                if not finished:
                    send({'type': 'error', 'kind': 'runner_exit',
                          'message': f'The τ²-retail runner stopped (exit {process.returncode}): '
                                     + (' | '.join(list(tail)[-3:]) or 'no output')[:400]})
            except (BrokenPipeError, ConnectionResetError):
                pass  # the page closed the stream
            finally:
                if process.poll() is None:
                    process.kill()

        def _stream(self, conv_id, mode, retries=None, fault='wrong_order'):
            if mode not in MODE_KEYS or (conv_id not in trajectories and conv_id != RETAIL_ID):
                self._json({'error': 'unknown trajectory or mode'}, HTTPStatus.BAD_REQUEST)
                return
            if conv_id == RETAIL_ID:
                if retries not in RETAIL_RETRIES or fault not in RETAIL_FAULTS:
                    self._json({'error': f'retries must be one of {RETAIL_RETRIES} and fault one of {RETAIL_FAULTS}'},
                               HTTPStatus.BAD_REQUEST)
                    return
                self._stream_retail(mode, retries, fault)
                return
            uses_model = next(m['uses_model'] for m in MODES if m['key'] == mode)
            send = self._start_stream()

            try:
                if uses_model and not model_ready:
                    send({'type': 'error', 'kind': 'not_configured',
                          'message': 'Model modes need LiteLLM and credentials; start the server with --env-file.'})
                    return
                for event in run_events(build_auditor(mode, model), trajectories[conv_id], mode):
                    send(event)
            except (BrokenPipeError, ConnectionResetError):
                pass  # the page navigated away mid-run
            except Exception as exc:  # report, never crash the server mid-demo
                try:
                    send({'type': 'error', 'kind': type(exc).__name__, 'message': str(exc)[:300]})
                except OSError:
                    pass

        def do_GET(self):
            url = urlparse(self.path)
            if url.path in ('/', '/index.html'):
                self._static('index.html')
            elif url.path.startswith('/static/'):
                self._static(url.path.removeprefix('/static/'))
            elif url.path == '/api/config':
                self._json({'model': model, 'max_tokens': MAX_TOKENS, 'timeout': TIMEOUT,
                            'model_ready': model_ready, 'retail_ready': retail is not None and model_ready,
                            'modes': MODES, 'trajectories': views})
            elif url.path == '/api/run':
                query = parse_qs(url.query)
                raw = query.get('retries', [''])[0]
                retries = int(raw) if raw.isdigit() else None
                self._stream(query.get('trajectory', [''])[0], query.get('mode', [''])[0], retries,
                             query.get('fault', ['wrong_order'])[0])
            else:
                self.send_error(HTTPStatus.NOT_FOUND)

    return Handler


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--env-file', type=Path, help='dotenv file with the audit model credentials')
    parser.add_argument('--model', default=DEFAULT_MODEL, help=f'audit model (default {DEFAULT_MODEL})')
    parser.add_argument('--data-dir', type=Path, default=DEFAULT_DATA_DIR)
    parser.add_argument('--host', default='127.0.0.1')
    parser.add_argument('--port', type=int, default=8000)
    parser.add_argument('--open', action='store_true', help='open the page in the default browser')
    parser.add_argument('--tau2-dir', type=Path, default=DEFAULT_TAU2_DIR,
                        help='tau2-bench checkout with its .venv, for the live τ²-retail episode')
    args = parser.parse_args(argv)

    try:
        trajectories = load_showcase(args.data_dir)
    except (OSError, ValueError, ImportError) as exc:
        parser.error(f'cannot load AFTraj data: {exc} (download it with python -m aftraj.data download)')
    views = [retail_view(item) if item.kind == 'retail' else trajectory_view(trajectories[item.conv_id], item)
             for item in SHOWCASE]

    model_ready, notes = True, []
    try:
        import litellm  # noqa: F401
    except ImportError:
        model_ready = False
        notes.append('LiteLLM is not installed: model modes are disabled (use aftraj/requirements-model.txt).')
    if args.env_file is not None:
        if not args.env_file.is_file():
            parser.error('--env-file must name an existing file')
        from dotenv import load_dotenv
        load_dotenv(args.env_file, override=False)
    if not os.environ.get('OPENAI_API_KEY') and args.model.startswith('openai/'):
        model_ready = False
        notes.append('OPENAI_API_KEY is not set: model modes are disabled (pass --env-file).')

    retail = None
    tau2_dir = args.tau2_dir.resolve()
    if not (tau2_dir / '.venv').is_dir():
        notes.append(f'No tau2-bench environment at {tau2_dir}: the τ²-retail episode is disabled (--tau2-dir).')
    elif shutil.which('uv') is None:
        notes.append('uv is not on PATH: the τ²-retail episode is disabled.')
    elif not RETAIL_CHECKPOINT.is_file():
        notes.append(f'Missing {RETAIL_CHECKPOINT}: the τ²-retail episode is disabled.')
    else:
        retail = {'tau2_dir': tau2_dir}

    server = ThreadingHTTPServer((args.host, args.port),
                                 make_handler(trajectories, views, args.model, model_ready, retail))
    url = f'http://{args.host}:{args.port}'
    print(f'Audit demo on {url}  (model {args.model}, model modes {"on" if model_ready else "OFF"}, '
          f'τ²-retail episode {"on" if retail and model_ready else "OFF"})')
    for note in notes:
        print('  ' + note)
    if args.open:
        threading.Timer(0.5, webbrowser.open, args=(url,)).start()
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print('\nStopped.')
    finally:
        server.server_close()


if __name__ == '__main__':
    main()
