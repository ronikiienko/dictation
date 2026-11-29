"""Error rate of a model's text against the hand corrections (experiments/ft/data/corrections.json, status ok).

Words: lowercase, punctuation dropped except ' and - inside words ("built-in" is one word, "built in" two).
Reported twice: all words, and without fillers (uh um hmm mm ah er oh) and immediate repeats ("I I" -> "I").
Also lists every take whose text differs a lot from the hypothesis (mismatched audio/text check).

  python3 experiments/ft/score.py [hyp.jsonl=experiments/ft/data/ane.jsonl] [--days=YYYYMMDD-YYYYMMDD] [--diffs]
hyp.jsonl: lines with "wav" or "take" + "text" (check.rs output or conf.jsonl).
"""
import json, re, sys, difflib

D = 'experiments/ft/data/'
args = [a for a in sys.argv[1:] if not a.startswith('--')]
days = next((a.split('=')[1] for a in sys.argv if a.startswith('--days=')), '00000000-99999999').split('-')
hyp_file = args[0] if args else D + 'ane.jsonl'
FILLERS = {'uh', 'um', 'hmm', 'mm', 'ah', 'er', 'oh'}


def words(t):
    return re.findall(r"[a-z0-9]+(?:['-][a-z0-9]+)*", t.lower().replace('’', "'"))


def clean(ws):
    out = [w for w in ws if w not in FILLERS]
    return [w for i, w in enumerate(out) if i == 0 or w != out[i - 1]]


def edits(ref, hyp):
    sm = difflib.SequenceMatcher(None, ref, hyp, autojunk=False)
    ops = [(o, ref[i1:i2], hyp[j1:j2]) for o, i1, i2, j1, j2 in sm.get_opcodes() if o != 'equal']
    # word errors: substitutions + deletions + insertions (a replace of n by m words counts max(n, m))
    return sum(max(len(a), len(b)) for _, a, b in ops), ops


def main():
    corr = json.load(open(D + 'corrections.json'))
    hyp = {}
    for l in open(hyp_file):
        d = json.loads(l)
        hyp[(d.get('take') or d['wav']).rsplit('.', 1)[0]] = d['text']
    pool = {json.loads(l)['take']: json.loads(l) for l in open(D + 'pool.jsonl')}

    tot = {'all': [0, 0], 'clean': [0, 0]}
    rows = []
    for take, c in sorted(corr.items()):
        if c['status'] != 'ok' or take not in hyp or not days[0] <= take[:8] <= days[1]: continue
        r, h = words(c['text']), words(hyp[take])
        e, ops = edits(r, h)
        ec, _ = edits(clean(r), clean(h))
        tot['all'][0] += e; tot['all'][1] += len(r)
        tot['clean'][0] += ec; tot['clean'][1] += len(clean(r))
        rows.append((take, len(r), e, ec, ops))

    n_ok = sum(c['status'] == 'ok' and days[0] <= t[:8] <= days[1] for t, c in corr.items())
    print(f"{hyp_file}: {len(rows)} of {n_ok} corrected takes, {sum(pool[t]['seconds'] for t, *_ in rows if t in pool) / 60:.1f} min")
    for k, (e, n) in tot.items():
        print(f"  WER {k:5s}: {e}/{n} = {e / max(n, 1) * 100:.2f}%")
    print("takes with > 30% of words wrong (check audio/text match):",
          [t for t, n, e, *_ in rows if n and e / n > 0.3] or 'none')
    if '--diffs' in sys.argv:
        for take, n, e, ec, ops in rows:
            if ops: print(f"{take} ({e}/{n}):", '; '.join(f"{' '.join(a) or '∅'} -> {' '.join(b) or '∅'}" for _, a, b in ops))


if __name__ == '__main__':
    main()
