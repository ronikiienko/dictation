"""Pick a varied set of English takes from the app's recordings for hand correction (fine-tuning data).

Spread over days and lengths; half chosen for rare words (within this corpus), half at random. Skips names logged twice (file collision before 0.1.5), empty, < 2 s,
Cyrillic, duplicate texts, the reference takes in experiments/bench/labels.jsonl and takes already in the pool.
Writes experiments/ft/data/pool.jsonl (appends) and an m4a per take into experiments/ft/data/audio/ for the page.

  python3 experiments/ft/pick.py [minutes=12] [seed=1]
"""
import json, os, random, re, subprocess, sys, collections

REC = os.path.expanduser('~/Library/Application Support/dictation/recordings/' if sys.platform == 'darwin'
                         else '~/.local/share/dictation/recordings/')  # the app's data folder (directories crate)
D = 'experiments/ft/data/'
minutes = float(sys.argv[1]) if len(sys.argv) > 1 else 12
random.seed(int(sys.argv[2]) if len(sys.argv) > 2 else 1)
os.makedirs(D + 'audio', exist_ok=True)

refs = {json.loads(l)['wav'] for l in open('experiments/bench/labels.jsonl')}
pool = [json.loads(l) for l in open(D + 'pool.jsonl')] if os.path.exists(D + 'pool.jsonl') else []
have = {p['take'] for p in pool}
files = set(os.listdir(REC))
words = lambda t: re.findall(r"[a-z']+", t.lower())

log = [json.loads(l) for l in open(REC + 'log.jsonl')]
# Before 0.1.5 two takes saved in the same second shared one file name: the file holds the later take's audio, so
# the log's text and length may belong to another take. Skip every name that appears more than once.
names = collections.Counter((d.get('wav') or d.get('opus')).rsplit('.', 1)[0] for d in log)
takes, seen = [], set()
for d in log:
    name = d.get('wav') or d.get('opus')
    stem = name.rsplit('.', 1)[0]
    if names[stem] > 1: continue
    t = d['text'].strip()
    if not t or d['seconds'] < 2 or re.search('[Ѐ-ӿ]', t): continue
    if stem + '.wav' in refs or stem in have: continue
    key = ' '.join(words(t))
    if key in seen: continue
    seen.add(key)
    audio = stem + '.wav' if stem + '.wav' in files else stem + '.opus' if stem + '.opus' in files else None
    if audio: takes.append(dict(take=stem, audio=audio, seconds=d['seconds'], text=t, day=stem[:8]))

freq = collections.Counter(w for t in takes for w in set(words(t['text'])))
for t in takes:  # rarity: mean of 1/count over the take's words, so a few rare words stand out
    ws = words(t['text'])
    t['rare'] = sum(1 / freq[w] for w in ws) / max(len(ws), 1)

bucket = lambda s: 0 if s < 5 else 1 if s < 15 else 2 if s < 30 else 3
groups = collections.defaultdict(list)  # (day, length bucket) -> takes
for t in takes: groups[(t['day'], bucket(t['seconds']))].append(t)
for g in groups.values(): random.shuffle(g)

budget, total, picked, turn = minutes * 60, 0.0, [], 0
keys = sorted(groups)
while total < budget and any(groups.values()):
    for k in keys:
        g = groups[k]
        if not g or total >= budget: continue
        if k[1] == 3 and total + g[0]['seconds'] > budget * 1.1: continue  # long take would overshoot
        t = max(g, key=lambda x: x['rare']) if turn % 2 == 0 else g[0]
        g.remove(t); turn += 1
        t['why'] = 'rare words' if turn % 2 == 1 else 'random'
        picked.append(t); total += t['seconds']

for t in picked:
    out = D + 'audio/' + t['take'] + '.m4a'
    if not os.path.exists(out):
        subprocess.run(['ffmpeg', '-v', 'error', '-y', '-i', REC + t['audio'], '-ac', '1', '-c:a', 'aac', '-b:a', '96k', out], check=True)
picked.sort(key=lambda t: t['take'])
with open(D + 'pool.jsonl', 'a') as f:
    for t in picked:
        f.write(json.dumps({k: t[k] for k in ('take', 'audio', 'seconds', 'day', 'why', 'text')}, ensure_ascii=False) + '\n')
print(len(picked), 'takes,', round(total / 60, 1), 'min, days', collections.Counter(t['day'] for t in picked))
