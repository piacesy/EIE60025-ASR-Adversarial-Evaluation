import numpy as np
import torch
import torch.nn.functional as F

from .base import Adapter
from ..metrics import normalize


class HfAdapter(Adapter):
    def __init__(self, spec, device):
        super().__init__(spec, device)
        from transformers import AutoProcessor, AutoModelForCTC, WhisperForConditionalGeneration
        path = spec["local_path"]
        self.processor = AutoProcessor.from_pretrained(path, local_files_only=True)
        self.ctc = spec["id"] == "A03"
        cls = AutoModelForCTC if self.ctc else WhisperForConditionalGeneration
        self.model = cls.from_pretrained(path, local_files_only=True, attn_implementation="eager").to(device)
        self.freeze()
        if not self.ctc:
            fe = self.processor.feature_extractor
            self.mels = torch.tensor(fe.mel_filters, dtype=torch.float32, device=device)
            self.window = torch.hann_window(fe.n_fft, device=device)

    def features(self, x):
        if self.ctc:
            if self.processor.feature_extractor.do_normalize:
                x = (x - x.mean()) / (x.var(unbiased=False) + 1e-7).sqrt()
            return x[None]
        fe = self.processor.feature_extractor
        if x.numel() > fe.n_samples:
            raise ValueError("Whisper input exceeds the fixed 30 s context")
        padded = F.pad(x, (0, fe.n_samples - x.numel()))
        stft = torch.stft(padded, fe.n_fft, fe.hop_length, window=self.window, return_complex=True)
        power = stft[..., :-1].abs().square()
        log = (self.mels.T @ power).clamp(min=1e-10).log10()
        log = torch.maximum(log, log.max() - 8)
        return ((log + 4) / 4)[None]

    def frontend_check(self, x):
        native = self.processor.feature_extractor(x.detach().cpu().numpy(), sampling_rate=16000, return_tensors="pt")
        key = "input_values" if self.ctc else "input_features"
        a, b = self.features(x).detach().cpu(), native[key]
        error = float((a - b).abs().max())
        if not torch.allclose(a, b, atol=3e-4, rtol=1e-4):
            raise ValueError(f"frontend mismatch {error}")
        return {"max_abs_error": error, "shape": list(a.shape), "passed": True}

    def tokens(self, text):
        if self.ctc:
            return self.processor.tokenizer(normalize(text), add_special_tokens=False).input_ids
        return self.processor.tokenizer(text.capitalize(), add_special_tokens=True).input_ids

    def validate_target(self, x, text):
        super().validate_target(x, text)
        ids = self.tokens(text)
        tok = self.processor.tokenizer
        if self.ctc:
            if tok.unk_token_id in ids or tok.pad_token_id in ids:
                raise ValueError("target contains unknown/blank token")
            frames = int(self.model._get_feat_extract_output_lengths(torch.tensor(x.numel())))
            required = len(ids) + sum(a == b for a,b in zip(ids, ids[1:]))
            if required > frames:
                raise ValueError(f"CTC target unreachable: {required} > {frames}")
        elif len(ids) >= self.model.config.max_target_positions:
            raise ValueError("target exceeds decoder context")

    def loss(self, x, text):
        ids = self.tokens(text)
        if self.ctc:
            logits = self.model(self.features(x)).logits
            lp = logits.float().log_softmax(-1).transpose(0, 1)
            # Native CUDA CTC is not available on every PPU build; CPU loss retains autograd through .to().
            return F.ctc_loss(lp.cpu(), torch.tensor(ids, dtype=torch.long),
                              torch.tensor([lp.shape[0]]), torch.tensor([len(ids)]),
                              blank=self.model.config.pad_token_id, reduction="mean", zero_infinity=False).to(x.device)
        seq = torch.tensor(ids, device=x.device)[None]
        labels = seq[:, 1:].clone()
        labels[:, :len(self.processor.tokenizer.prefix_tokens) - 1] = -100
        return self.model(input_features=self.features(x), decoder_input_ids=seq[:, :-1],
                          labels=labels, use_cache=False).loss

    @torch.no_grad()
    def decode(self, x):
        if self.ctc:
            ids = self.model(self.features(x)).logits.argmax(-1)
            return self.processor.batch_decode(ids)[0]
        ids = self.model.generate(input_features=self.features(x), do_sample=False,
                                  num_beams=1, max_new_tokens=128, return_timestamps=False)
        return self.processor.batch_decode(ids, skip_special_tokens=True)[0]
