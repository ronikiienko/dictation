"""ElevenLabs Scribe as the teacher: transcribe takes, keep the result locally, delete the transcript on their side.

Key: .cache/secrets/elevenlabs.env (ELEVENLABS_API_KEY=...; .cache is ignored by git). Never printed.
Word-for-word: no_verbatim=false (fillers, false starts kept), no audio-event tags. Language: auto-detected.
Output: experiments/ft/data/scribe/<take>.json (the API response: text, language, words with times).

  <venv>/bin/python experiments/ft/scribe.py balance
  <venv>/bin/python experiments/ft/scribe.py run <audio>...      (skips takes already done)
"""
import json, os, sys, time, urllib.error, urllib.request, uuid

API = 'https://api.elevenlabs.io/v1'
OUT = 'experiments/ft/data/scribe/'
KEY = dict(l.strip().split('=', 1) for l in open('.cache/secrets/elevenlabs.env') if '=' in l)['ELEVENLABS_API_KEY']


def call(method, path, body=None, ctype=None, ok404=False):
    req = urllib.request.Request(API + path, data=body, method=method, headers={'xi-api-key': KEY, **({'Content-Type': ctype} if ctype else {})})
    try:
        with urllib.request.urlopen(req, timeout=300) as r:
            data = r.read()
            return json.loads(data) if data else {}
    except urllib.error.HTTPError as e:
        if ok404 and e.code == 404: return None
        raise SystemExit(f'{method} {path}: HTTP {e.code}: {e.read().decode(errors="replace")[:500]}')


def balance():
    s = call('GET', '/user/subscription')
    return s.get('character_count'), s.get('character_limit')


def transcribe(path):
    fields = {'model_id': 'scribe_v3', 'no_verbatim': 'false', 'tag_audio_events': 'false', 'timestamps_granularity': 'word'}
    b = uuid.uuid4().hex
    body = b''.join(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode() for k, v in fields.items())
    body += (f'--{b}\r\nContent-Disposition: form-data; name="file"; filename="{os.path.basename(path)}"\r\n'
             f'Content-Type: application/octet-stream\r\n\r\n').encode() + open(path, 'rb').read() + f'\r\n--{b}--\r\n'.encode()
    r = call('POST', '/speech-to-text', body, f'multipart/form-data; boundary={b}')
    tid = r.get('transcription_id')
    if tid:  # keep nothing on their side (404 = they didn't store it)
        r['deleted'] = call('DELETE', f'/speech-to-text/transcripts/{tid}', ok404=True) is not None
    return r


if __name__ == '__main__':
    if sys.argv[1] == 'balance':
        used, limit = balance(); print(f'credits used {used} of {limit}')
    elif sys.argv[1] == 'run':
        os.makedirs(OUT, exist_ok=True)
        for p in sys.argv[2:]:
            take = os.path.basename(p).rsplit('.', 1)[0]
            if os.path.exists(OUT + take + '.json'): continue
            t0 = time.time(); r = transcribe(p)
            json.dump(r, open(OUT + take + '.json', 'w'), ensure_ascii=False, indent=1)
            print(f"{take} {time.time() - t0:.1f}s [{r.get('language_code')}] {r.get('text', '')[:100]}", flush=True)
