"""Whose voice is in each take: a speaker embedding per take (microsoft/wavlm-base-plus-sv, x-vector), cosine similarity
to the user's voice = the mean embedding of all takes (almost all are the user's). Low similarity -> probably someone
else (or not speech). Takes are embedded in 10 s windows (whole long takes don't fit attention memory); per take: the
mean of its windows' embeddings and the lowest window similarity (a take that is partly someone else).

  DEVICE=cuda|cpu <venv>/bin/python experiments/ft/speaker.py <recordings dir> <out.jsonl>
Model: .cache/hf/wavlm-base-plus-sv. Audio: ffmpeg, 16 kHz mono.
"""
import json, os, subprocess, sys
import numpy as np, torch
from transformers import AutoFeatureExtractor, WavLMForXVector

M = '.cache/hf/wavlm-base-plus-sv'
rec, out_path = sys.argv[1], sys.argv[2]
dev = os.environ.get('DEVICE', 'cuda' if torch.cuda.is_available() else 'cpu')
fe = AutoFeatureExtractor.from_pretrained(M)
model = WavLMForXVector.from_pretrained(M).to(dev).eval()
WIN, MIN = 10 * 16000, 16000  # 10 s windows; a last piece shorter than 1 s joins the previous window


def audio(path):
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', path, '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


@torch.no_grad()
def embed(pcm):
    cuts = list(range(0, len(pcm), WIN))
    if len(cuts) > 1 and len(pcm) - cuts[-1] < MIN: cuts.pop()
    pieces = [pcm[a:b] for a, b in zip(cuts, cuts[1:] + [len(pcm)])]
    embs = []
    for p in pieces:
        x = fe(p, sampling_rate=16000, return_tensors='pt').to(dev)
        embs.append(torch.nn.functional.normalize(model(**x).embeddings, dim=-1)[0].cpu().numpy())
    return np.array(embs), [len(p) / 16000 for p in pieces]


log = [json.loads(l) for l in open(os.path.join(rec, 'log.jsonl')) if l.strip()]
names = sorted({x['opus'] if x.get('opus') and os.path.exists(os.path.join(rec, x['opus'])) else x['wav'] for x in log})
done = {}
if os.path.exists(out_path + '.emb.npz'):  # resume
    z = np.load(out_path + '.emb.npz', allow_pickle=True); done = z['d'].item()
for i, n in enumerate(names):
    if n in done: continue
    pcm = audio(os.path.join(rec, n))
    if len(pcm) < 0.5 * 16000: done[n] = None; continue  # too short for a voice print
    done[n] = embed(pcm)
    if i % 200 == 0:
        print(f'{i}/{len(names)}', flush=True); np.savez(out_path + '.emb.npz', d=np.array(done, dtype=object))
np.savez(out_path + '.emb.npz', d=np.array(done, dtype=object))

# user's voice: mean of all take embeddings (each take weighted by its speech length), then once more without the
# 5% least similar takes (so other voices don't pull the reference)
takes = {n: (e.mean(0) / np.linalg.norm(e.mean(0)), e, s) for n, v in done.items() if v is not None for e, s in [v]}
def ref(keep):
    m = sum(takes[n][0] * sum(takes[n][2]) for n in keep); return m / np.linalg.norm(m)
r = ref(takes)
sim = {n: float(t[0] @ r) for n, t in takes.items()}
r = ref(sorted(takes, key=sim.get)[len(takes) // 20:])
texts = {(x.get('opus') or x.get('wav')).rsplit('.', 1)[0]: x['text'] for x in log}
with open(out_path, 'w') as f:
    for n in names:
        t = takes.get(n)
        row = dict(take=n.rsplit('.', 1)[0], file=n)
        if t is None: row.update(sim=None, note='shorter than 0.5 s')
        else: row.update(sim=round(float(t[0] @ r), 4), min_window=round(float((t[1] @ r).min()), 4), seconds=round(sum(t[2]), 2))
        row['text'] = texts.get(row['take'], '')
        f.write(json.dumps(row, ensure_ascii=False) + '\n')
print('wrote', out_path)
