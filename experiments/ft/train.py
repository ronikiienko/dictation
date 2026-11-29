"""LoRA fine-tune of Parakeet Ultra's encoder on the hand-corrected takes, merged back into a normal model.safetensors
(same names, dtypes and extra tensors as moondream's file, so the app's Neural Engine build takes it unchanged).

Patches: q/k/v/o projections + both feed-forward layers of all 24 encoder blocks (rank R, scale ALPHA/R). The base
model is frozen and runs in eval mode (no dropout/layerdrop, batch norm keeps its statistics). Input = the app's own
log-mel per take (experiments/meldump.rs -> .cache/ft/mel/<take>.mel), labels = the corrected text's token ids.

  [DEVICE=cuda|mps|cpu] <venv>/bin/python experiments/ft/train.py <out dir> --train-days 20261120-20261124
      [--epochs 4] [--lr 2e-4] [--rank 8] [--trial]
--trial: one step on the longest training take, prints time and memory, writes nothing.
"""
import argparse, json, math, os, random, time
import numpy as np, torch, torch.nn as nn, torch.utils.checkpoint
from safetensors import safe_open
from safetensors.torch import save_file
from tokenizers import Tokenizer
from transformers import ParakeetForTDT
from transformers.loss.loss_tdt import tdt_loss  # called directly: its wrapper casts ids to int32, which gather on MPS rejects

M = '.cache/hf/parakeet-ultra'
D = 'experiments/ft/data/'
MEL = '.cache/ft/mel/'
ap = argparse.ArgumentParser()
ap.add_argument('out'); ap.add_argument('--train-days', required=True)
ap.add_argument('--epochs', type=int, default=4); ap.add_argument('--lr', type=float, default=2e-4)
ap.add_argument('--rank', type=int, default=8); ap.add_argument('--alpha', type=float, default=16)
ap.add_argument('--max-seconds', type=float, default=1e9); ap.add_argument('--trial', action='store_true')
a = ap.parse_args()
dev = os.environ.get('DEVICE', 'cuda' if torch.cuda.is_available() else 'mps' if torch.backends.mps.is_available() else 'cpu')
torch.manual_seed(0); random.seed(0)

# ---- data: corrected takes ("ok") of the training days, split by day
lo, hi = a.train_days.split('-')
corr = json.load(open(D + 'corrections.json'))
tok = Tokenizer.from_file(M + '/tokenizer.json')
def item(take):
    mel = np.fromfile(MEL + take + '.mel', np.float32).reshape(-1, 128)
    return dict(take=take, mel=torch.from_numpy(mel), ids=tok.encode(corr[take]['text']).ids)
train = [item(t) for t, c in sorted(corr.items()) if c['status'] == 'ok' and lo <= t[:8] <= hi]
held = [item(t) for t, c in sorted(corr.items()) if c['status'] == 'ok' and not lo <= t[:8] <= hi]
train = [x for x in train if len(x['mel']) <= a.max_seconds * 100]
print(f"train {len(train)} takes {sum(len(x['mel']) for x in train) / 6000:.1f} min, held out {len(held)} takes", flush=True)

# ---- model: fp16 frozen base, fp32 LoRA
model = ParakeetForTDT.from_pretrained(M, dtype=torch.float16).to(dev).eval()
for p in model.parameters(): p.requires_grad_(False)
cfg = model.config

class LoRA(nn.Module):
    def __init__(self, base, r, alpha):
        super().__init__()
        self.base, self.scale = base, alpha / r
        self.A = nn.Parameter(torch.empty(r, base.in_features, device=base.weight.device))
        self.B = nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        nn.init.kaiming_uniform_(self.A, a=math.sqrt(5))
    def forward(self, x):
        return self.base(x) + ((x.float() @ self.A.T @ self.B.T) * self.scale).to(x.dtype)

patched = {}
for i, layer in enumerate(model.encoder.layers):
    for path in ('self_attn.q_proj', 'self_attn.k_proj', 'self_attn.v_proj', 'self_attn.o_proj',
                 'feed_forward1.linear1', 'feed_forward1.linear2', 'feed_forward2.linear1', 'feed_forward2.linear2'):
        parent, name = layer.get_submodule(path.rsplit('.', 1)[0]), path.rsplit('.', 1)[1]
        m = LoRA(getattr(parent, name), a.rank, a.alpha); setattr(parent, name, m)
        patched[f'encoder.layers.{i}.{path}.weight'] = m
params = [p for m in patched.values() for p in (m.A, m.B)]
# Recompute each encoder block in the backward pass instead of keeping its activations (memory grows with take length;
# exact, eval mode has no randomness). A 66 s take ran out of memory without this.
for layer in model.encoder.layers:
    layer.forward = (lambda f: lambda *x, **k: torch.utils.checkpoint.checkpoint(f, *x, use_reentrant=False, **k))(layer.forward)
print(f"LoRA: {len(patched)} layers, {sum(p.numel() for p in params) / 1e6:.2f}M trainable", flush=True)

V, BLANK = cfg.vocab_size, cfg.blank_token_id

def joint3(enc, dh, nxt):
    """Joint over all (frame, label position) pairs, reduced to what the TDT loss reads: per pair the log-probs of
    blank, of the next label, and of everything else ([.., 3], they sum to 1 in probability, so log_softmax of them is
    themselves), plus the duration logits ([.., 5]). The full [T, U+1, 8198] tensor only exists per chunk."""
    lg = model.joint(encoder_hidden_states=enc[:, :, None, :], decoder_hidden_states=dh[:, None, :, :]).float()
    tl = lg[..., :V]
    lse = tl.logsumexp(-1)
    idx = nxt.view(1, 1, -1, 1).expand(*tl.shape[:3], 1)
    lb, ll = tl[..., BLANK] - lse, tl.gather(-1, idx)[..., 0] - lse
    rest = tl.scatter(-1, idx, float('-inf'))
    rest[..., BLANK] = float('-inf')
    lr = rest.logsumexp(-1) - lse
    return torch.stack([lb, ll, lr], -1), lg[..., V:].clone()  # a copy: a view would keep the chunk's whole lg alive

def loss_of(x, chunk=16, full=False):
    feats = x['mel'][None].to(dev, torch.float16)
    mask = torch.ones(feats.shape[:2], dtype=torch.long, device=dev)
    dec_in = torch.tensor([[BLANK] + x['ids']], device=dev)
    enc = model.get_audio_features(input_features=feats, attention_mask=mask)
    dh = model.decoder(dec_in)
    stage('encoder + decoder')
    lengths = dict(logit_lengths=enc.attention_mask.sum(-1).long(), target_lengths=torch.tensor([len(x['ids'])], device=dev))
    if full:  # reference: the library's way, whole vocabulary (memory grows with frames x labels x 8198)
        lg = model.joint(encoder_hidden_states=enc.pooler_output[:, :, None, :], decoder_hidden_states=dh[:, None, :, :]).float()
        return tdt_loss(token_logits=lg[..., :V], duration_logits=lg[..., V:], targets=torch.tensor([x['ids']], device=dev),
                        blank_token_id=BLANK, durations=cfg.durations, **lengths)
    nxt = torch.tensor(x['ids'] + [0], device=dev)  # label after each decoder position (last row: unused)
    e = enc.pooler_output
    parts = [torch.utils.checkpoint.checkpoint(joint3, e[:, i:i + chunk], dh, nxt, use_reentrant=False)
             for i in range(0, e.shape[1], chunk)]
    tok3, dur = torch.cat([p[0] for p in parts], 1), torch.cat([p[1] for p in parts], 1)
    stage('joint (chunked)')
    return tdt_loss(token_logits=tok3, duration_logits=dur, targets=torch.ones(1, len(x['ids']), dtype=torch.long, device=dev),
                    blank_token_id=0, durations=cfg.durations, **lengths)

STAGES = os.environ.get('STAGES')
def stage(name):
    if STAGES: sync(); print(f'  {name}: {mem()}', flush=True)

def mem():
    if dev == 'mps':
        return f"mps alloc {torch.mps.current_allocated_memory() / 2**30:.2f} GB, driver {torch.mps.driver_allocated_memory() / 2**30:.2f} GB"
    if dev == 'cuda':
        return f"cuda alloc {torch.cuda.memory_allocated() / 2**30:.2f} GB, peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GB"
    return ''

def sync():
    if dev == 'mps': torch.mps.synchronize()
    elif dev == 'cuda': torch.cuda.synchronize()

if a.trial:
    x = min(train, key=lambda x: len(x['mel']))  # reduced loss == the library's full one (value and gradient)
    lf = loss_of(x, full=True); lf.backward(); gf = patched['encoder.layers.5.self_attn.q_proj.weight'].B.grad.clone()
    for p in params: p.grad = None
    lr_ = loss_of(x); lr_.backward(); gr = patched['encoder.layers.5.self_attn.q_proj.weight'].B.grad.clone()
    for p in params: p.grad = None
    print(f"check on {x['take']} ({len(x['mel']) / 100:.1f} s): loss full {lf.item():.5f} reduced {lr_.item():.5f}, "
          f"grad max|diff| {(gf - gr).abs().max().item():.2e} (max|grad| {gf.abs().max().item():.2e})", flush=True)
    x = max(train, key=lambda x: len(x['mel']))
    print(f"longest: {x['take']} {len(x['mel']) / 100:.1f} s, {len(x['ids'])} tokens", flush=True)
    for k in range(2):
        t0 = time.time(); l = loss_of(x); stage('loss'); l.backward(); stage('backward'); sync()
        print(f"trial step {k}: {x['take']} {len(x['mel']) / 100:.1f} s, {len(x['ids'])} tokens, loss {l.item():.3f}, "
              f"{time.time() - t0:.1f} s, {mem()}", flush=True)
    raise SystemExit

@torch.no_grad()
def held_loss():
    return sum(loss_of(x).item() for x in held) / len(held)

opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.0)
print(f"epoch 0: held-out loss {held_loss():.4f}", flush=True)
for ep in range(1, a.epochs + 1):
    random.shuffle(train); t0 = time.time(); tl = 0
    for x in train:
        l = loss_of(x); l.backward(); opt.step(); opt.zero_grad(); tl += l.item()
    print(f"epoch {ep}: train loss {tl / len(train):.4f}, held-out loss {held_loss():.4f}, {time.time() - t0:.0f} s, {mem()}", flush=True)

# ---- merge into the original file's tensors (same names/dtypes; everything else copied as is)
os.makedirs(a.out, exist_ok=True)
out = {}
with safe_open(M + '/model.safetensors', 'pt') as f:
    meta = f.metadata()
    for k in f.keys():
        t = f.get_tensor(k)
        if k in patched:
            m = patched[k]
            t = (t.float() + (m.B.detach().float().cpu() @ m.A.detach().float().cpu()) * m.scale).to(t.dtype)
        out[k] = t
save_file(out, a.out + '/model.safetensors', metadata=meta)
json.dump(vars(a), open(a.out + '/args.json', 'w'), indent=1)
print('wrote', a.out + '/model.safetensors', flush=True)
