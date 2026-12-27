import math
from pathlib import Path

import numpy as np
import soundfile as sf
import torch


def load_audio(path, device="cpu"):
    info = sf.info(path)
    if (info.samplerate, info.channels, info.subtype) != (16000, 1, "PCM_16"):
        raise ValueError(f"Expected mono 16 kHz PCM16: {path}: {info}")
    x, _ = sf.read(path, dtype="int16")
    return torch.from_numpy(x.astype(np.float32) / 32768).to(device)


def epsilon_for(x, db=-35.0):
    eps = float(x.abs().max()) * 10 ** (db / 20)
    if not math.isfinite(eps) or eps <= 0:
        raise ValueError("Invalid or silent waveform")
    return eps


def project(x, clean, eps):
    return torch.maximum(torch.minimum(x, clean + eps), clean - eps).clamp(-1, 32767 / 32768)


def pcm_project(x, clean, eps):
    # Project in integer sample units so rounding cannot violate the true saved-file bound.
    base = torch.round(clean * 32768)
    radius = math.floor(eps * 32768)
    q = torch.round(x * 32768)
    q = torch.maximum(torch.minimum(q, base + radius), base - radius).clamp(-32768, 32767)
    return q / 32768


def save_audio(path, x, clean, eps):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    q = pcm_project(x.detach(), clean, eps)
    sf.write(path, (q.cpu().numpy() * 32768).astype(np.int16), 16000, subtype="PCM_16")
    y = load_audio(path, clean.device)
    if y.shape != clean.shape or float((y - clean).abs().max()) > eps + 1e-8:
        raise RuntimeError("Saved waveform violates threat model")
    return y


def perturbation(clean, adv):
    delta = adv - clean
    energy = float(delta.square().sum())
    return {"linf": float(delta.abs().max()), "rms": float(delta.square().mean().sqrt()),
            "snr_db": None if energy == 0 else 10 * math.log10(float(clean.square().sum()) / energy)}
