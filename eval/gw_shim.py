"""A stand-in for the validator's gateway, built from its own functions: the harness posts /v1/completions with
optional images, the call goes to the engine as the validator sends it, and the reply comes back in completions form."""
import json, sys, http.server, httpx
from microtensor_subnet.validator.sandbox import services
ENGINE = sys.argv[1]; PORT = int(sys.argv[2]); CALLS = {"n": 0}
class H(http.server.BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        body["temperature"] = 0; body["stream"] = False; body.setdefault("model", "slm")
        target, payload = services.upstream("/v1/completions", body)
        r = httpx.post(ENGINE.rstrip("/") + target, json=payload, timeout=900)
        CALLS["n"] += 1
        if r.status_code != 200:
            self.send_response(r.status_code); self.end_headers(); self.wfile.write(r.content); return
        d = r.json(); c = d["choices"][0]; u = d.get("usage") or {}
        out = {"id": "slm", "object": "text_completion", "model": "slm",
               "choices": [{"index": 0, "text": services.choice_text(c), "finish_reason": str(c.get("finish_reason") or "stop"), "logprobs": None}],
               "usage": {"prompt_tokens": int(u.get("prompt_tokens") or 0), "completion_tokens": int(u.get("completion_tokens") or 0)}}
        raw = json.dumps(out).encode(); self.send_response(200); self.send_header("content-type", "application/json"); self.send_header("content-length", str(len(raw))); self.end_headers(); self.wfile.write(raw)
http.server.ThreadingHTTPServer((sys.argv[3] if len(sys.argv) > 3 else "127.0.0.1", PORT), H).serve_forever()
