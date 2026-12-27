from .base import IntegrationBlocked


def load_adapter(spec, device="cuda:0"):
    kind = spec.get("adapter")
    if kind == "hf":
        from .hf import HfAdapter
        return HfAdapter(spec, device)
    if kind == "qwen":
        from .qwen import QwenAdapter
        return QwenAdapter(spec, device)
    if kind == "nemo":
        from .nemo import NemoAdapter
        return NemoAdapter(spec, device)
    if kind == "funasr":
        from .funasr import FunAsrAdapter
        return FunAsrAdapter(spec, device)
    if kind == "espnet":
        from .espnet import EspnetAdapter
        return EspnetAdapter(spec, device)
    if kind == "wenet":
        from .wenet import WenetAdapter
        return WenetAdapter(spec, device)
    if kind == "icefall":
        from .icefall import IcefallAdapter
        return IcefallAdapter(spec, device)
    if kind == "maskctc":
        from .maskctc import MaskCtcAdapter
        return MaskCtcAdapter(spec, device)
    raise IntegrationBlocked(spec.get("blocker", "Native backend adapter has not passed implementation checks"))
