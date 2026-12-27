"""Create uv projects beside the repo. Preserve the host's custom PPU PyTorch."""
import argparse
import json
import shutil
import subprocess
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UVS = ROOT.parent / "uvs"
UV = os.environ.get("UV_BIN") or shutil.which("uv") or str(UVS / ".tools/bin/uv")
ENVS = {
    "HfAsr": ["transformers==4.57.1", "librosa>=0.11", "sentencepiece", "pytest"],
    "QwenAsr": ["qwen-asr", "librosa>=0.11"],
    "NemoAsr": ["nemo-toolkit[asr]>=2.5,<3", "pyarrow<22", "datasets<4.5"],
    "EspnetAsr": ["espnet", "espnet-model-zoo"],
    "FunAsr": ["funasr", "modelscope", "librosa>=0.11"],
    "KaldiAsr": ["pocketsphinx", "vosk"],
    "WenetAsr": ["sentencepiece", "typeguard==2.13.3"],
    "IcefallAsr": ["lhotse", "sentencepiece", "kaldi-native-fbank"],
    "MambaAsr": ["speechbrain", "transformers==5.3.0", "librosa>=0.11", "sentencepiece"],
    "SpeechLm": ["transformers==4.44.1", "librosa>=0.11", "sentencepiece", "tiktoken", "accelerate"],
}


def setup(name):
    env = UVS / name
    env.mkdir(parents=True, exist_ok=True)
    deps = ["asr-attack-lab", *ENVS[name]]
    content = f'''[project]
name = "asr-env-{name.lower()}"
version = "0.1.0"
requires-python = ">=3.12,<3.13"
dependencies = {json.dumps(deps)}

[tool.uv]
package = false
# torch/torchaudio are custom PPU builds supplied by the container.
exclude-dependencies = ["torch", "torchaudio", "torchvision", "triton"]

[tool.uv.sources]
asr-attack-lab = {{ path = "../../AsrAttackLab", editable = true }}
'''
    lockdir = ROOT / "environments" / name
    if not (env / "pyproject.toml").exists():
        if (lockdir / "uv.lock").exists():
            for f in ("pyproject.toml", "uv.lock"):
                shutil.copy2(lockdir / f, env / f)
        else:
            (env / "pyproject.toml").write_text(content)
    if not (env / ".venv/bin/python").exists():
        subprocess.run([UV, "venv", "--python", sys.executable, "--system-site-packages", str(env / ".venv")], check=True)
    locked = ["--locked"] if (env / "uv.lock").exists() else []
    subprocess.run([UV, "sync", *locked, "--project", str(env)], check=True)
    subprocess.run([str(env / ".venv/bin/python"), "-c", "import sys, torch; from pathlib import Path; assert torch.__version__=='2.9.0'; assert not Path(torch.__file__).is_relative_to(sys.prefix); print(torch.__version__,torch.cuda.is_available())"], check=True)
    # Keep the supplied lock snapshots read-only. uv manages the runtime copy in uvs.


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("names", nargs="*", choices=list(ENVS))
    args = p.parse_args()
    failures = {}
    for name in args.names or ENVS:
        try:
            setup(name)
        except Exception as e:
            failures[name] = str(e)
            print(f"FAILED {name}: {e}", flush=True)
    if failures:
        raise SystemExit(1)
