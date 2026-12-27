import torch

from .base import Adapter
from ..metrics import normalize


class FunAsrAdapter(Adapter):
    def __init__(self, spec, device):
        super().__init__(spec,device)
        from funasr import AutoModel
        self.native=AutoModel(model=spec["local_path"],device=device,disable_update=True,
                              disable_pbar=True,disable_log=True)
        self.model=self.native.model
        self.frontend=self.native.kwargs["frontend"]
        self.tokenizer=self.native.kwargs["tokenizer"]
        self.frontend.dither=0.0
        self.model.sampling_ratio=0.0
        self.freeze()

    def features(self,x):
        f,n=self.frontend(x[None],torch.tensor([x.numel()],device=x.device))
        return f.to(self.device),n.to(self.device)

    def frontend_check(self,x):
        with torch.no_grad():
            a,n=self.features(x)
            b,bn=self.frontend(x.detach().cpu()[None],torch.tensor([x.numel()]))
        error=float((a.cpu()-b).abs().max())
        if not torch.allclose(a.cpu(),b,atol=2e-3,rtol=2e-4):
            raise ValueError(f"FunASR native frontend mismatch {error}")
        return {"passed":True,"max_abs_error":error,"shape":list(a.shape),"dither":0}

    def tokens(self,text):
        # SentencePiece ids differ from this checkpoint's output vocabulary.
        pieces=self.tokenizer.text2tokens(normalize(text).lower())
        return [self.tokenizer.token2id.get(p,self.tokenizer.unk_id) for p in pieces]

    def validate_target(self,x,text):
        super().validate_target(x,text)
        ids=self.tokens(text)
        if not ids or self.tokenizer.unk_id in ids:
            raise ValueError("Unrepresentable Paraformer text")
        recovered=self.tokenizer.tokens2text([self.tokenizer.token_list[i] for i in ids])
        if normalize(recovered)!=normalize(text):
            raise ValueError("Paraformer model-vocabulary roundtrip failed")

    def loss(self,x,text):
        f,n=self.features(x)
        ids=torch.tensor(self.tokens(text),device=self.device)[None]
        return self.model(speech=f,speech_lengths=n,text=ids,
                          text_lengths=torch.tensor([ids.shape[1]],device=self.device))[0]

    @torch.no_grad()
    def decode(self,x):
        # AutoModel.generate resets kwargs from a deep-copied initialization
        # snapshot, which otherwise restores frontend.dither=1.0. Pass the
        # explicitly configured frontend on every native decode.
        result=self.native.generate(input=x.detach().cpu().numpy(),batch_size=1,
                                    disable_pbar=True,frontend=self.frontend)
        return result[0]["text"]

    def metadata(self):
        return {**super().metadata(),"dither":0,"decode_frontend_override":True,"loss_sampling_ratio":0,
                "target_token_ids":"SentencePiece pieces mapped through model tokens.json",
                "ctc_weight":self.model.ctc_weight,"predictor_weight":self.model.predictor_weight,
                "predictor_bias":self.model.predictor_bias,"decode_length":"native predicted"}
