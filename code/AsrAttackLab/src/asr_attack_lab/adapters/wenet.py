import subprocess
import sys
from pathlib import Path

import sentencepiece as spm
import torch
import torchaudio.compliance.kaldi as kaldi
import yaml

from .base import Adapter
from ..io import ROOT
from ..metrics import normalize


class WenetAdapter(Adapter):
    def __init__(self,spec,device):
        super().__init__(spec,device)
        code=ROOT / "assets/code/Wenet"
        sys.path.insert(0,str(code))
        from wenet.utils.init_model import init_model
        root=Path(spec["local_path"])/"librispeech_u2pp_conformer_exp"
        cfg=yaml.safe_load((root/"train.yaml").read_text())
        cfg["cmvn_file"]=str(root/"global_cmvn")
        self.model=init_model(cfg)
        state=torch.load(root/"final.pt",map_location="cpu",weights_only=True)
        # Older WeNet stored concat projections even with concat_after=False.
        # New code omits these unused modules. Verify the switch before dropping them.
        self.unused_concat_keys=[]
        current=self.model.state_dict()
        for key in list(state):
            if key not in current and '.concat_linear' in key:
                layer_path=key.split('.concat_linear')[0]
                layer=self.model.get_submodule(layer_path)
                if layer.concat_after:
                    raise ValueError(f"Active concat layer missing: {key}")
                self.unused_concat_keys.append(key)
                state.pop(key)
        self.model.load_state_dict(state,strict=True)
        self.model.to(device)
        self.freeze()
        self.sp=spm.SentencePieceProcessor(model_file=str(root/"train_960_unigram5000.model"))
        self.vocab={line.split()[0]:int(line.split()[1]) for line in (root/"units.txt").read_text().splitlines()}
        self.reverse_vocab={v:k for k,v in self.vocab.items()}
        self.chunk_size=16
        self.left_chunks=-1
        self.code_commit=subprocess.check_output(["git","rev-parse","HEAD"],cwd=code,text=True).strip()

    def features(self,x):
        return kaldi.fbank(x[None]*32768,num_mel_bins=80,frame_length=25,frame_shift=10,
                           dither=0,energy_floor=0,sample_frequency=16000)[None]

    def frontend_check(self,x):
        a=self.features(x).detach().cpu()
        b=self.features(x.detach().cpu())
        error=float((a-b).abs().max())
        if not torch.allclose(a,b,atol=2e-3,rtol=2e-4):
            raise ValueError(f"WeNet fbank mismatch {error}")
        return {"passed":True,"max_abs_error":error,"native_kaldi_frontend":True}

    def tokens(self,text):
        return [self.vocab[p] for p in self.sp.encode(normalize(text),out_type=str)]

    def validate_target(self,x,text):
        super().validate_target(x,text)
        ids=self.tokens(text)
        if not ids or self.vocab.get('<unk>') in ids:
            raise ValueError("Unknown token in WeNet target")

    def loss(self,x,text):
        feats=self.features(x)
        enc,mask=self.model.encoder.forward_chunk_by_chunk(feats,self.chunk_size,self.left_chunks)
        ids=torch.tensor(self.tokens(text),device=x.device)[None]
        lengths=torch.tensor([ids.shape[1]],device=x.device)
        ctc=self.model.ctc(enc,mask.squeeze(1).sum(1),ids,lengths)
        att,_=self.model._calc_att_loss(enc,mask,ids,lengths)
        return self.model.ctc_weight*ctc+(1-self.model.ctc_weight)*att

    @torch.no_grad()
    def decode(self,x):
        feats=self.features(x)
        ids,_=self.model.attention_rescoring(feats,torch.tensor([feats.shape[1]],device=x.device),
                   beam_size=10,decoding_chunk_size=self.chunk_size,num_decoding_left_chunks=self.left_chunks,
                   ctc_weight=.3,simulate_streaming=True,reverse_weight=.3)
        return ''.join(self.reverse_vocab[i] for i in ids).replace('▁',' ').strip()

    def metadata(self):
        return {**super().metadata(),"code_commit":self.code_commit,"chunk_size_encoder_frames":16,
                "unused_checkpoint_keys":self.unused_concat_keys,
                "left_chunks":-1,"decode":"native chunk-by-chunk + attention rescoring; fresh caches per utterance",
                "threat":"full waveform available during optimization; streamed replay",
                "beam_size":10,"ctc_weight":.3,"reverse_weight":.3,"dither":0}
