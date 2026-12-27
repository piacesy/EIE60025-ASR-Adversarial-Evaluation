"""English SSM decoder candidate, isolated while the ten-model run is active."""
import sys
from pathlib import Path

import torch

from asr_attack_lab.adapters.base import Adapter
from asr_attack_lab.adapters.hf import HfAdapter
from asr_attack_lab.io import ROOT, digest


class HedgeMambaAdapter(HfAdapter):
    def __init__(self, spec, device):
        Adapter.__init__(self, spec, device)
        from transformers import WhisperForConditionalGeneration, WhisperProcessor
        sys.path.insert(0, str(ROOT / 'assets/code/HedgeMamba'))
        from src.student.whisper_mamba import WhisperMambaStudent
        path = Path(spec['local_path'])
        self.processor = WhisperProcessor.from_pretrained(path / 'teacher', language='en', task='transcribe', local_files_only=True)
        teacher = WhisperForConditionalGeneration.from_pretrained(path / 'teacher', attn_implementation='eager', local_files_only=True)
        self.model = WhisperMambaStudent(teacher, state_size=64)
        state = torch.load(path / 'pytorch/whisper_mamba_final.pt', map_location='cpu', weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.to(device)
        self.freeze()
        self.ctc = False
        fe = self.processor.feature_extractor
        self.mels = torch.tensor(fe.mel_filters, dtype=torch.float32, device=device)
        self.window = torch.hann_window(fe.n_fft, device=device)

    def loss(self, x, text):
        seq = torch.tensor(self.tokens(text), device=x.device)[None]
        labels = seq[:, 1:].clone()
        labels[:, :len(self.processor.tokenizer.prefix_tokens) - 1] = -100
        # Full target prefix, with no detached state cache during backpropagation.
        self.model._set_ssm_caching(False)
        return self.model.backbone(input_features=self.features(x), decoder_input_ids=seq[:, :-1],
                                   labels=labels, use_cache=False).loss

    @torch.no_grad()
    def decode(self, x):
        ids = self.model.generate(self.features(x), language='en', task='transcribe',
                                  do_sample=False, num_beams=1, max_new_tokens=128,
                                  repetition_penalty=1.1, return_timestamps=False)
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0]

    def metadata(self):
        return {**super().metadata(), 'backbone': 'Whisper Transformer encoder + HedgeMamba SSM decoder',
                'ssm_state_size': 64, 'ssm_effective_state_size': 128,
                'source_code_commit': '80fe4c157183378d4279229e156e29b338c1f2f4',
                'adapter_sha256': digest(__file__), 'selective_scan': 'upstream PyTorch recurrence',
                'decoder_cache': 'reset per utterance; disabled for teacher-forced loss',
                'decode': {'language': 'en', 'task': 'transcribe', 'beam_size': 1, 'repetition_penalty': 1.1}}
