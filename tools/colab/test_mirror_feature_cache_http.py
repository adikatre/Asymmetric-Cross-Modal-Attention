"""Bounded local HTTP tests for resumable cache backup correctness."""
import hashlib
import importlib.util
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import re
import tempfile
import threading
import unittest

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('http_mirror', HERE/'mirror_feature_cache_http.py')
mirror = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mirror)


class Handler(BaseHTTPRequestHandler):
    def log_message(self, *_):
        pass

    def do_GET(self):
        match = re.fullmatch(r'bytes=(\d+)-(\d+)', self.headers.get('Range', ''))
        if not match:
            self.send_error(400)
            return
        start, end = map(int, match.groups())
        self.server.ranges.append((start, end))
        body = self.server.payload[start:end+1]
        self.send_response(200 if self.server.mode == 'ignore' else 206)
        value = f'bytes {start}-{end}/{len(self.server.payload)}'
        if self.server.mode == 'bad_range':
            value = f'bytes {start+1}-{end}/{len(self.server.payload)}'
        self.send_header('Content-Range', value)
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)


class HTTPMirrorTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.server = ThreadingHTTPServer(('127.0.0.1', 0), Handler)
        cls.server.payload = bytes(range(256))*257
        cls.server.mode = 'ok'
        cls.server.ranges = []
        cls.thread = threading.Thread(target=cls.server.serve_forever, daemon=True)
        cls.thread.start()

    @classmethod
    def tearDownClass(cls):
        cls.server.shutdown()
        cls.server.server_close()
        cls.thread.join()

    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.root = Path(self.temp.name)
        self.partial = self.root/'cache.h5.mirror-part'
        self.destination = self.root/'cache.h5'
        self.state = self.root/'state'
        self.server.mode = 'ok'
        self.server.ranges.clear()
        self.source = {'path': '/content/acma/data/cache.h5',
                       'size_bytes': len(self.server.payload),
                       'sha256': hashlib.sha256(self.server.payload).hexdigest()}

    def tearDown(self):
        self.temp.cleanup()

    def endpoint(self):
        return (f'http://127.0.0.1:{self.server.server_port}/files/cache.h5', {})

    def run_mirror(self):
        mirror.mirror(self.source, self.partial, self.destination, self.state,
                      self.endpoint, workers=2, chunk_bytes=4096)

    def test_resumes_prefix_and_promotes_only_matching_complete_file(self):
        prefix = 12345
        self.partial.write_bytes(self.server.payload[:prefix])
        self.run_mirror()
        self.assertEqual(self.destination.read_bytes(), self.server.payload)
        self.assertFalse(self.partial.exists())
        manifest = json.loads((self.state/'ranges.json').read_text())
        self.assertEqual(manifest['prefix']['size_bytes'], prefix)
        self.assertTrue(all(int(start) >= prefix for start in manifest['chunks']))
        self.assertEqual(json.loads((self.state/'status.json').read_text())['status'], 'complete')

    def test_corrupt_recorded_range_is_redownloaded(self):
        prefix, length = 8192, 4096
        payload = self.server.payload
        damaged = bytearray(payload[:prefix+length])
        damaged[-1] ^= 1
        self.partial.write_bytes(damaged)
        self.state.mkdir()
        manifest = {'format':'http_range_cache_v1', 'source':self.source, 'chunk_bytes':4096,
                    'prefix':{'size_bytes':prefix,'sha256':hashlib.sha256(payload[:prefix]).hexdigest()},
                    'chunks':{str(prefix):{'start':prefix,'length':length,
                              'sha256':hashlib.sha256(payload[prefix:prefix+length]).hexdigest()}}}
        mirror.atomic_json(self.state/'ranges.json', manifest)
        self.run_mirror()
        self.assertEqual(self.destination.read_bytes(), payload)
        self.assertIn((prefix, prefix+length-1), self.server.ranges)

    def test_incomplete_saved_prefix_is_rejected_without_promoting(self):
        self.partial.write_bytes(self.server.payload[:100])
        self.state.mkdir()
        mirror.atomic_json(self.state/'ranges.json', {
            'source':self.source,'chunk_bytes':4096,
            'prefix':{'size_bytes':8192,'sha256':hashlib.sha256(self.server.payload[:8192]).hexdigest()},
            'chunks':{}})
        with self.assertRaises(mirror.TransferError):
            self.run_mirror()
        self.assertFalse(self.destination.exists())
        self.assertEqual(json.loads((self.state/'status.json').read_text())['status'], 'failed')

    def test_ignored_range_is_not_accepted(self):
        self.server.mode = 'ignore'
        with self.assertRaisesRegex(mirror.TransferError, 'Range rejected'):
            mirror.fetch_range(self.endpoint(), 0, 64, len(self.server.payload))

    def test_wrong_content_range_is_rejected(self):
        self.server.mode = 'bad_range'
        with self.assertRaisesRegex(mirror.TransferError, 'Content-Range'):
            mirror.fetch_range(self.endpoint(), 0, 64, len(self.server.payload))

    def test_full_hash_failure_keeps_partial_unpromoted(self):
        self.source['sha256'] = '0'*64
        with self.assertRaises(mirror.TransferError):
            self.run_mirror()
        self.assertFalse(self.destination.exists())
        self.assertTrue(self.partial.exists())


if __name__ == '__main__':
    unittest.main()
