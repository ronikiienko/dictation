"""WER of check.rs output on the English read reference takes (experiments/bench/labels.jsonl, kind "read", refs
without the spoken fillers/slips: only for before/after comparison, see NOTES.md).
  python3 experiments/ft/score_refs.py <check output .jsonl>...
"""
import json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from score import words, edits

labels = [json.loads(l) for l in open('experiments/bench/labels.jsonl')]
refs = {d['wav']: d['ref'] for d in labels if d['kind'] == 'read' and '_uk_' not in d['ref']}
for f in sys.argv[1:]:
    hyp = {json.loads(l)['wav']: json.loads(l)['text'] for l in open(f)}
    e = n = 0
    for wav, ref in refs.items():
        r = words(open('experiments/bench/' + ref).read())
        k, _ = edits(r, words(hyp[wav])); e += k; n += len(r)
    print(f"{f}: {len(refs)} read takes, WER {e}/{n} = {e / n * 100:.2f}%")
