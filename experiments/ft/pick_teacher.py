"""Pick takes to send to a teacher model (first try: 1 hour), from both machines' recordings.

Candidates: takes of the training days (test days = TEST_DAYS stay out), minus: empty text, < 1 s, file names logged
twice (before 0.1.5 the later take overwrote the earlier one's audio), takes already in corrections.json (they have
the user's own labels), the read reference takes (experiments/bench/labels.jsonl + the Nov 15 ones in NOTES.md).
Repeats (same words, e.g. mic tests "Hello, hello") keep at most 2.
Confidence: Parakeet Ultra greedy decode (experiments/ft/conf.py), per take the share of words with confidence < 0.95
(caught 76% of the real errors on the corrected takes). Cached in .cache/ft/conf/<machine>.jsonl.
Selection, per machine in proportion to its candidate minutes: 2/3 of the time from the highest share of unsure words,
1/3 random from the rest; no day gets more than DAY_CAP of a machine's hard part. The hard part needs >= HARD_MIN_WORDS
words (else the share ranking fills it with mic tests like "Hello, hello"); the random part takes any length.

  DTYPE=float16 <venv>/bin/python experiments/ft/pick_teacher.py <out.jsonl> [--minutes 60]
  sources: mac = the share's recordings (SHARE env), laptop = ~/.local/share/dictation/recordings
"""
import argparse, collections, json, os, random, re, subprocess, sys
import numpy as np

ap = argparse.ArgumentParser(); ap.add_argument('out'); ap.add_argument('--minutes', type=float, default=60)
a = ap.parse_args()
SOURCES = {'mac': os.environ['SHARE'],
           'laptop': os.path.expanduser('~/.local/share/dictation/recordings')}
TEST_DAYS = ('20261125', '20261128')
UNSURE, HARD_SHARE, DAY_CAP, MAX_REPEAT, HARD_MIN_WORDS = 0.95, 2 / 3, 0.35, 2, 3
corr = json.load(open('experiments/ft/data/corrections.json'))
refs = {json.loads(l)['wav'].rsplit('.', 1)[0] for l in open('experiments/bench/labels.jsonl')}
refs |= {'20261115-141151', '20261115-141800', '20261115-181554', '20261115-203034'}  # NOTES.md "Model selection"


def words(t):
    return re.findall(r"[a-z0-9а-яіїєґ]+(?:['-][a-z0-9а-яіїєґ]+)*", t.lower().replace('’', "'"))


cands, why = [], collections.Counter()
for m, d in SOURCES.items():
    log = [json.loads(l) for l in open(os.path.join(d, 'log.jsonl')) if l.strip()]
    files = set(os.listdir(d))
    named = collections.Counter(x.get('opus') if x.get('opus') in files else x.get('wav') for x in log)
    for x in log:
        f = x.get('opus') if x.get('opus') in files else x.get('wav')
        take, text = f.rsplit('.', 1)[0], x.get('text', x.get('parakeet', ''))
        r = ('test day' if TEST_DAYS[0] <= take[:8] <= TEST_DAYS[1] else 'empty' if not text.strip()
             else 'under 1 s' if x['seconds'] < 1 else 'shared file name' if named[f] > 1
             else 'corrected' if m == 'mac' and take in corr else 'reference take' if take in refs else None)
        if r: why[(m, r)] += 1; continue
        cands.append(dict(machine=m, take=take, path=os.path.join(d, f), seconds=x['seconds'], log_text=text))
seen = collections.Counter()
keep = []
for c in sorted(cands, key=lambda c: (c['machine'], c['take'])):
    k = ' '.join(words(c['log_text']))
    seen[k] += 1
    if seen[k] > MAX_REPEAT: why[(c['machine'], 'repeat')] += 1; continue
    keep.append(c)
cands = keep
print('left out:', dict(why))
for m in SOURCES:
    cm = [c for c in cands if c['machine'] == m]
    print(f'candidates {m}: {len(cm)} takes, {sum(c["seconds"] for c in cm) / 60:.1f} min', flush=True)

# ---- confidence (cached per machine)
os.makedirs('.cache/ft/conf', exist_ok=True)
conf_rows = {}
for m in SOURCES:
    p = f'.cache/ft/conf/{m}.jsonl'
    if os.path.exists(p):
        for l in open(p): r = json.loads(l); conf_rows[(m, r['take'])] = r
todo = [c for c in cands if (c['machine'], c['take']) not in conf_rows]
if todo:
    sys.path.insert(0, 'experiments/ft'); import conf
    def audio(path):
        raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'],
                             capture_output=True, check=True).stdout
        return np.frombuffer(raw, np.float32)
    outs = {m: open(f'.cache/ft/conf/{m}.jsonl', 'a') for m in SOURCES}
    for i, c in enumerate(todo):
        toks = conf.decode(audio(c['path']))
        r = dict(take=c['take'], text=conf.tok.decode([k for k, _, _ in toks]), words=conf.words(toks))
        outs[c['machine']].write(json.dumps(r, ensure_ascii=False) + '\n'); outs[c['machine']].flush()
        conf_rows[(c['machine'], c['take'])] = r
        if i % 100 == 0: print(f'confidence {i}/{len(todo)}', flush=True)
for c in cands:
    r = conf_rows[(c['machine'], c['take'])]
    c['text'] = r['text']; c['n_words'] = len(r['words'])
    c['unsure'] = round(sum(p < UNSURE for _, p in r['words']) / max(len(r['words']), 1), 3)

# ---- selection
rng = random.Random(0)
total = sum(c['seconds'] for c in cands)
picked = []
for m in SOURCES:
    cm = [c for c in cands if c['machine'] == m and c['n_words'] > 0]
    quota = a.minutes * 60 * sum(c['seconds'] for c in cm) / total
    hard_q, used, per_day = quota * HARD_SHARE, 0.0, collections.Counter()
    for c in sorted(cm, key=lambda c: (-c['unsure'], c['take'])):
        if used >= hard_q: break
        if c['unsure'] == 0 or c['n_words'] < HARD_MIN_WORDS or per_day[c['take'][:8]] + c['seconds'] > DAY_CAP * hard_q: continue
        c['why'] = 'unsure'; picked.append(c); used += c['seconds']; per_day[c['take'][:8]] += c['seconds']
    rest = [c for c in cm if 'why' not in c]; rng.shuffle(rest)
    for c in rest:
        if used >= quota: break
        c['why'] = 'random'; picked.append(c); used += c['seconds']

with open(a.out, 'w') as f:
    for c in sorted(picked, key=lambda c: (c['machine'], c['take'])):
        f.write(json.dumps({k: c[k] for k in ('machine', 'take', 'path', 'seconds', 'why', 'unsure', 'n_words', 'text')},
                           ensure_ascii=False) + '\n')
by = collections.defaultdict(lambda: [0, 0.0])
for c in picked: by[(c['machine'], c['why'])][0] += 1; by[(c['machine'], c['why'])][1] += c['seconds']
for k, (n, s) in sorted(by.items()): print(f'{k[0]:6s} {k[1]:6s} {n:4d} takes {s / 60:5.1f} min')
print(f'total {len(picked)} takes, {sum(c["seconds"] for c in picked) / 60:.1f} min -> {a.out}')
