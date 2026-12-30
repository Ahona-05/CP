"""ECAPA-TDNN: turns a voice into 192 numbers that describe who is speaking."""
import threading

import numpy as np

from .config import MODEL_FILE

_lock = threading.Lock()
_parts = None


def _load():
    global _parts
    if _parts is None:
        import torch
        from speechbrain.lobes.features import Fbank
        from speechbrain.lobes.models.ECAPA_TDNN import ECAPA_TDNN
        from speechbrain.processing.features import InputNormalization

        if not MODEL_FILE.exists():      # first run on a new computer: needs internet once
            from huggingface_hub import hf_hub_download
            MODEL_FILE.parent.mkdir(parents=True, exist_ok=True)
            hf_hub_download("speechbrain/spkrec-ecapa-voxceleb", MODEL_FILE.name,
                            local_dir=str(MODEL_FILE.parent))
        model = ECAPA_TDNN(80, channels=[1024] * 4 + [3072], kernel_sizes=[5, 3, 3, 3, 1],
                           dilations=[1, 2, 3, 4, 1], attention_channels=128, lin_neurons=192)
        model.load_state_dict(torch.load(MODEL_FILE, map_location="cpu", weights_only=True))
        model.eval()
        _parts = (torch, Fbank(n_mels=80),
                  InputNormalization(norm_type="sentence", std_norm=False), model)
    return _parts


def embed(audio):
    """Voiceprint (length 1) of a mono 16 kHz signal."""
    with _lock:
        torch, fbank, normalizer, model = _load()
        with torch.no_grad():
            features = fbank(torch.from_numpy(np.ascontiguousarray(audio, dtype=np.float32))[None])
            features = normalizer(features, torch.ones(1))
            vector = model(features)[0, 0].numpy()
    return vector / (np.linalg.norm(vector) + 1e-10)
