"""Does the Python (transformers) input match the app's? For each take dumped by `--example meldump`:
audio samples (app's media::read vs ffmpeg), log-mel (app vs transformers' ParakeetFeatureExtractor on the app's own
samples), and the decoded text with each mel (same greedy decoder as conf.py).

  .cache/venv-coreml/bin/python experiments/ft/melcheck.py <meldump dir>
"""
import glob, os, subprocess, sys
import numpy as np

DIR = sys.argv[1]
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from conf import fe, tok, decode_mel, REC  # loads the model (DEVICE env, default mps)
text = lambda mel: tok.decode([k for k, _, _ in decode_mel(mel)])


for pcm_path in sorted(glob.glob(DIR + '/*.pcm')):
    stem = os.path.basename(pcm_path)[:-4]
    pcm = np.fromfile(pcm_path, np.float32)
    app = np.fromfile(DIR + f'/{stem}.mel', np.float32).reshape(-1, 128)
    src_file = next(f for f in (REC + stem + '.wav', REC + stem + '.opus') if os.path.exists(f))
    ff = np.frombuffer(subprocess.run(['ffmpeg', '-v', 'error', '-i', src_file, '-ac', '1', '-ar', '16000', '-f', 'f32le', '-'],
                                      capture_output=True, check=True).stdout, np.float32)
    n = min(len(ff), len(pcm))
    f = fe(pcm, sampling_rate=16000, return_tensors='np')
    hf = f['input_features'][0]; valid = int(f['attention_mask'][0].sum())
    m = min(len(hf), len(app)) - 1  # last app frame is the centre-padding frame (0)
    dm = np.abs(hf[:m] - app[:m])
    t_app, t_hf = text(app), text(hf[:valid])
    print(f"{stem} {os.path.splitext(src_file)[1]} samples app {len(pcm)} ffmpeg {len(ff)} max|diff| {np.abs(ff[:n] - pcm[:n]).max():.2e}"
          f" | frames app {len(app)} hf {len(hf)} (valid {valid}) mel max|diff| {dm.max():.3e} mean {dm.mean():.2e}"
          f" | text same: {t_app == t_hf}")
    if t_app != t_hf: print('   app mel:', t_app, '\n   hf  mel:', t_hf)
