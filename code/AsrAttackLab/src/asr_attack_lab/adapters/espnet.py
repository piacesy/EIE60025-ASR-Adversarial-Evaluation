from pathlib import Path

import torch
import yaml

from .base import Adapter
from ..metrics import normalize


class EspnetAdapter(Adapter):
    def __init__(self,spec,device):
        super().__init__(spec,device)
        from espnet2.bin.asr_inference import Speech2Text
        root=Path(spec["local_path"])
        config=next(root.glob("exp/*/config.yaml"))
        cfg=yaml.safe_load(config.read_text())
        stats=next(root.glob("exp/*/train/feats_stats.npz"))
        cfg["normalize_conf"]["stats_file"]=str(stats.relative_to(Path.cwd())) if stats.is_relative_to(Path.cwd()) else str(stats)
        patched=root / "local_config.yaml"
        patched.write_text(yaml.safe_dump(cfg))
        bpemodel=next(root.glob("data/**/bpe.model"))
        weights=next(root.glob("exp/*/*.pth"))
        self.native=Speech2Text(asr_train_config=str(patched),asr_model_file=str(weights),
                  bpemodel=str(bpemodel),device=device,beam_size=10,ctc_weight=0.3,lm_weight=0.0)
        self.model=self.native.asr_model
        self.model.error_calculator=None
        self.freeze()

    def frontend_check(self,x):
        n=torch.tensor([x.numel()],device=x.device)
        # The same native frontend is used by both training forward and Speech2Text.
        with torch.no_grad():
            a,_=self.model._extract_feats(x[None],n)
            b,_=self.model.frontend(x[None],n)
        error=float((a-b).abs().max())
        if error>1e-5:raise ValueError(f"ESPnet frontend mismatch {error}")
        return {"passed":True,"max_abs_error":error,"native_frontend_reused":True}

    def tokens(self,text):
        return self.native.converter.tokens2ids(self.native.tokenizer.text2tokens(normalize(text)))

    def validate_target(self,x,text):
        super().validate_target(x,text)
        ids=self.tokens(text)
        if not ids or self.native.converter.unk_id in ids:
            raise ValueError("Unknown token in ESPnet target")
        if self.model.ctc_weight>0:
            with torch.no_grad():
                _,length=self.model.encode(x[None],torch.tensor([x.numel()],device=x.device))
            required=len(ids)+sum(a==b for a,b in zip(ids,ids[1:]))
            if required>int(length[0]):
                raise ValueError(f'CTC target unreachable: {required} > {int(length[0])}')

    def loss(self,x,text):
        ids=torch.tensor(self.tokens(text),device=self.device)[None]
        return self.model(speech=x[None],speech_lengths=torch.tensor([x.numel()],device=x.device),
                          text=ids,text_lengths=torch.tensor([ids.shape[1]],device=x.device))[0]

    @torch.no_grad()
    def decode(self,x):
        return self.native(x)[0][0]

    def metadata(self):
        return {**super().metadata(),"loss_ctc_weight":self.model.ctc_weight,
                "decode_ctc_weight":0.3,"decode_lm_weight":0,"beam_size":10}
