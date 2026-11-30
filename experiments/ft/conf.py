"""Ultra's confidence per word on the correction pool: greedy TDT decoding like the app (src/asr/decoder.rs), each
emitted token with its softmax probability; a word's confidence = the lowest of its tokens. Whole take in one pass
(the app cuts takes > 30 s at pauses, so long takes may differ slightly from the log text).

  DEVICE=mps|cpu .cache/venv-coreml/bin/python experiments/ft/conf.py   (importable: model, fe, tok, decode_mel)
Model: .cache/hf/parakeet-ultra (moondream/parakeet-ultra fp16, same revision as the app's Neural Engine model).
Writes experiments/ft/data/conf.jsonl: take, text, log text, words [[word, conf]], seconds, ms.
"""
import json, os, subprocess, sys, time
import numpy as np, torch
from tokenizers import Tokenizer
from transformers import ParakeetForTDT, ParakeetFeatureExtractor

M = '.cache/hf/parakeet-ultra'
D = 'experiments/ft/data/'
REC = os.path.expanduser('~/Library/Application Support/dictation/recordings/' if sys.platform == 'darwin'
                         else '~/.local/share/dictation/recordings/')  # the app's data folder (directories crate)
dev = os.environ.get('DEVICE', 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')

model = ParakeetForTDT.from_pretrained(M, dtype=getattr(torch, os.environ.get('DTYPE', 'float32'))).to(dev).eval()  # DTYPE=float16: half the GPU memory
fe = ParakeetFeatureExtractor(feature_size=128)  # Ultra: 128 mel bands (default 80)
tok = Tokenizer.from_file(M + '/tokenizer.json')
cfg = model.config
V, BLANK, DUR = cfg.vocab_size, cfg.blank_token_id, cfg.durations


def audio(name):  # 16 kHz mono f32 via ffmpeg (wav or opus)
    raw = subprocess.run(['ffmpeg', '-v', 'error', '-i', REC + name, '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'],
                         capture_output=True, check=True).stdout
    return np.frombuffer(raw, np.float32)


def decode(pcm):
    f = fe(pcm, sampling_rate=16000, return_tensors='pt')
    return decode_mel(f.input_features[0], f.attention_mask[0])


@torch.no_grad()
def decode_mel(mel, mask=None):  # mel [frames, n_mels] -> [(token, prob, frame)]
    mel = torch.as_tensor(mel)[None].to(dev, model.dtype)
    mask = torch.ones(mel.shape[:2], dtype=torch.long) if mask is None else torch.as_tensor(mask)[None]
    enc = model.get_audio_features(input_features=mel, attention_mask=mask.to(dev)).pooler_output[0]  # [T, joint]
    T = enc.shape[0]
    emb, lstm, proj = model.decoder.embedding, model.decoder.lstm, model.decoder.decoder_projector
    state, last, out = None, BLANK, []

    def pred(last, state):
        o, s = lstm(emb(torch.tensor([[last]], device=dev)), state)
        return proj(o)[0, 0], s
    d, nstate = pred(last, state)
    t, sym = 0, 0
    while t < T:
        logits = model.joint.head(torch.relu(enc[t] + d))
        p = torch.softmax(logits[:V].float(), -1)
        k = int(p.argmax()); dur = DUR[int(logits[V:].argmax())]
        if k != BLANK:
            out.append((k, float(p[k]), t))
            state = nstate; d, nstate = pred(k, state)
            sym += 1
            if dur == 0 and sym >= cfg.max_symbols_per_step: dur = 1
        elif dur == 0: dur = 1
        if dur: sym = 0
        t += dur
    return out


def words(toks):  # [(word, conf)]: a piece starting with ▁ opens a word; conf = min over its pieces
    ws = []
    for k, p, _ in toks:
        piece = tok.id_to_token(k)
        if piece.startswith('▁') or not ws: ws.append([piece.lstrip('▁'), p])
        else: ws[-1][0] += piece; ws[-1][1] = min(ws[-1][1], p)
    return [[w, round(p, 4)] for w, p in ws if w]


def main():
  pool = [json.loads(l) for l in open(D + 'pool.jsonl')]
  decode(np.zeros(16000, np.float32))  # warm-up
  with open(D + 'conf.jsonl', 'w') as f:
    for p in pool:
        t0 = time.time()
        toks = decode(audio(p['audio']))
        ms = (time.time() - t0) * 1e3
        text = tok.decode([k for k, _, _ in toks])
        f.write(json.dumps(dict(take=p['take'], seconds=p['seconds'], ms=round(ms), text=text, log=p['text'],
                                words=words(toks)), ensure_ascii=False) + '\n'); f.flush()
        print(f"{p['take']} {p['seconds']:5.1f}s {ms:6.0f}ms same_as_log={text.strip() == p['text'].strip()}", flush=True)


if __name__ == '__main__':
    main()
