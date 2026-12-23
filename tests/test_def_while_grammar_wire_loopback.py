"""Actual HTTP helper pointed only at a JSON fixture on loopback; no model."""
from http.server import BaseHTTPRequestHandler, HTTPServer
import json
from threading import Thread

from shion_data.def_while_diagnostic_runner import curl_json
from shion_data.def_while_grammar_wire_prep import (
    PATH, FakeChatTransport, SyntheticReply, build_pair, canonical, decode_reply,
)


def test_loopback_mock_endpoint_receives_exact_pair():
    case = dict(id="wire_fixture_0", function="WireHTTP", params=["k"],
                instruction="Témoin de transport HTTP synthétique.",
                visible=[dict(args=[0], expected=0), dict(args=[1], expected=1)])
    pair = build_pair(case)
    received = []
    synthetic = SyntheticReply.from_text("@UVI\n! 17\n")
    class Endpoint(BaseHTTPRequestHandler):
        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            received.append((self.path, self.headers["Content-Type"], json.loads(body)))
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(synthetic.body)))
            self.end_headers()
            self.wfile.write(synthetic.body)
        def log_message(self, *_):
            pass

    # OS-assigned port, loopback only, no other service, key explicitly fake.
    with HTTPServer(("127.0.0.1", 0), Endpoint) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            for body in pair:
                result = curl_json(server.server_port, PATH, "synthetic-only",
                                   json.loads(body), timeout=5)
                assert decode_reply(SyntheticReply(canonical(result))) == ("@UVI\n! 17\n", "stop")
        finally:
            server.shutdown()
            thread.join(timeout=5)
    assert received == [(PATH, "application/json", json.loads(body)) for body in pair]
