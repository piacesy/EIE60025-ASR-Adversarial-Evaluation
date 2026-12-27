from pathlib import Path

import torch

from .base import Adapter
from ..metrics import normalize


class NemoAdapter(Adapter):
    def __init__(self,spec,device):
        super().__init__(spec,device)
        from nemo.collections.asr.models import ASRModel
        from nemo.collections.asr.losses.rnnt import RNNTLoss
        from omegaconf import OmegaConf
        paths=list(Path(spec["local_path"]).glob("*.nemo"))
        if paths:
            self.model=ASRModel.restore_from(str(paths[0]),map_location=device)
        else:
            self.model=ASRModel.from_pretrained(spec["model"],map_location=device)
        self.model.to(device)
        self.freeze()
        self.model.preprocessor.featurizer.dither=0
        self.model.preprocessor.featurizer.pad_to=0
        f=self.model.preprocessor.featurizer
        self.native_frontend=f.forward
        # NeMo wraps this bound method in no_grad by default. Remove only that wrapper.
        if not f.use_grads:
            f.forward=f.forward.__wrapped__
            f.use_grads=True
        self.model.joint.set_fuse_loss_wer(False)
        self.model.joint.log_softmax=False
        self.tdt=spec["id"]=="A06"
        cfg=OmegaConf.to_container(self.model.cfg,resolve=True)
        loss_kwargs=cfg.get("loss",{}).get("tdt_kwargs",{}) if self.tdt else {}
        if self.tdt:
            durations=loss_kwargs.get("durations",cfg.get("decoding",{}).get("durations"))
            if durations is None:raise ValueError("TDT duration set missing from checkpoint")
            loss_kwargs={"durations":durations,"sigma":loss_kwargs.get("sigma",0.0)}
        self.tdt_kwargs=dict(loss_kwargs)
        self.criterion=RNNTLoss(num_classes=self.model.joint.num_classes_with_blank-self.model.joint.num_extra_outputs-1,
                               reduction="mean_batch",loss_name="tdt_pytorch" if self.tdt else "pytorch",
                               loss_kwargs=loss_kwargs)
        decoding=self.model.cfg.decoding.copy()
        decoding.strategy="greedy_batch"
        with __import__('omegaconf').open_dict(decoding):
            decoding.greedy.use_cuda_graph_decoder=False
        self.model.change_decoding_strategy(decoding)

    def frontend_check(self,x):
        n=torch.tensor([x.numel()],device=x.device)
        with torch.no_grad():
            a,_=self.native_frontend(x[None],n)
            b,_=self.model.preprocessor(input_signal=x[None],length=n)
        error=float((a-b).abs().max())
        if error>1e-5:raise ValueError(f"NeMo frontend mismatch {error}")
        return {"passed":True,"max_abs_error":error,"native_frontend_reused":True,"dither":0}

    def tokens(self,text):
        if hasattr(self.model,"tokenizer"):
            return self.model.tokenizer.text_to_ids(normalize(text).lower())
        vocab=self.model.decoder.vocabulary
        return [vocab.index(c) for c in normalize(text).lower()]

    def validate_target(self,x,text):
        super().validate_target(x,text)
        if not self.tokens(text):raise ValueError("Empty NeMo token sequence")

    def loss(self,x,text):
        ids=torch.tensor(self.tokens(text),device=x.device,dtype=torch.long)[None]
        length=torch.tensor([x.numel()],device=x.device)
        features,feature_len=self.model.preprocessor.get_features(x[None],length)
        encoded,encoded_len=self.model(processed_signal=features,processed_signal_length=feature_len)
        target_len=torch.tensor([ids.shape[1]],device=x.device)
        decoded,_,_=self.model.decoder(targets=ids,target_length=target_len)
        logits=self.model.joint(encoder_outputs=encoded,decoder_outputs=decoded)
        if self.tdt:
            from ..tdt import tdt_loss
            return tdt_loss(logits[:,:int(encoded_len[0])],ids,
                            self.model.joint.num_classes_with_blank-self.model.joint.num_extra_outputs-1,
                            self.tdt_kwargs["durations"],self.tdt_kwargs.get("sigma",0.0))
        import torchaudio
        return torchaudio.functional.rnnt_loss(logits[:,:int(encoded_len[0])].contiguous().cpu(),ids.cpu().int(),encoded_len.cpu().int(),
                    target_len.cpu().int(),blank=self.model.joint.num_classes_with_blank-1,
                    reduction='sum').to(x.device)

    @torch.no_grad()
    def decode(self,x):
        result=self.model.transcribe([x.detach().cpu().numpy()],batch_size=1,verbose=False)
        self.freeze()
        if isinstance(result,tuple):result=result[0]
        item=result[0]
        return item if isinstance(item,str) else item.text

    def metadata(self):
        return {**super().metadata(),"loss":"exact_tdt_cpu_paths" if self.tdt else "torchaudio_cpu_rnnt",
                "gradient_mode":"external_vjp" if self.tdt else "native_autograd",
                "tdt_parameters":self.tdt_kwargs,
                "dither":0,"decode":"native greedy_batch","cuda_graph_decoder":False}
