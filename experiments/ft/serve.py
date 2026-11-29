"""Correction page for the fine-tuning pool: http://127.0.0.1:8765

Serves experiments/ft/page.html and data/audio/; GET /items = pool + saved corrections; POST /save {take, text, status}
writes data/corrections.json (whole file, rewritten atomically on every save).

  python3 experiments/ft/serve.py
"""
import json, os, http.server

ROOT = os.path.dirname(os.path.abspath(__file__))
D = os.path.join(ROOT, 'data')
CORR = os.path.join(D, 'corrections.json')


def load_corr():
    return json.load(open(CORR)) if os.path.exists(CORR) else {}


class H(http.server.SimpleHTTPRequestHandler):
    def __init__(self, *a, **k): super().__init__(*a, directory=ROOT, **k)

    def log_message(self, *a): pass

    def send_json(self, obj):
        b = json.dumps(obj, ensure_ascii=False).encode()
        self.send_response(200); self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(b))); self.end_headers(); self.wfile.write(b)

    def do_GET(self):
        if self.path in ('/', '/index.html'): self.path = '/page.html'
        if self.path == '/items':
            pool = [json.loads(l) for l in open(os.path.join(D, 'pool.jsonl'))]
            return self.send_json({'pool': pool, 'corr': load_corr()})
        return super().do_GET()

    def do_POST(self):
        if self.path != '/save': return self.send_error(404)
        d = json.loads(self.rfile.read(int(self.headers['Content-Length'])))
        c = load_corr()
        c[d['take']] = {'text': d['text'], 'status': d['status']}
        tmp = CORR + '.tmp'
        json.dump(c, open(tmp, 'w'), ensure_ascii=False, indent=1); os.replace(tmp, CORR)
        self.send_json({'ok': True})


http.server.ThreadingHTTPServer(('127.0.0.1', 8765), H).serve_forever()
