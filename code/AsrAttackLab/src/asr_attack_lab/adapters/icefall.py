from pathlib import Path

import numpy as np
import sentencepiece as spm
import torch
import torch.nn.functional as F
import torchaudio

from .base import Adapter
from ..metrics import normalize


class IcefallAdapter(Adapter):
    """Streaming JIT model, with autograd verified rather than assumed.

Chunking and max-one-symbol greedy search follow Icefall's
egs/librispeech/ASR/zipformer/jit_pretrained_streaming.py.
"""
    def __init__(self,spec,device):
        super().__init__(spec,device)
        torch._C._jit_set_profiling_executor(False)
        torch._C._jit_set_profiling_mode(False)
        torch._C._set_graph_executor_optimize(False)
        root=Path(spec['local_path'])
        self.model=torch.jit.load(str(root/'exp/jit_script_chunk_16_left_128.pt'),map_location=device)
        self.freeze()
        self.sp=spm.SentencePieceProcessor(model_file=str(root/'data/lang_bpe_500/bpe.model'))
        self.vocab={line.split()[0]:int(line.split()[1]) for line in (root/'data/lang_bpe_500/tokens.txt').read_text().splitlines()}
        self.reverse_vocab={v:k for k,v in self.vocab.items()}
        self.blank=self.model.decoder.blank_id
        self.context=self.model.decoder.context_size
        self.chunk=self.model.encoder.chunk_size*2
        self.window=self.chunk+self.model.encoder.pad_length

    def features(self,x):
        x=F.pad(x,(0,4800))
        f=torchaudio.compliance.kaldi.fbank(x[None],num_mel_bins=80,dither=0,
                  sample_frequency=16000,snip_edges=False,high_freq=-400,energy_floor=0)
        ready=(x.numel()-280)//160+1
        return f[:ready]

    def frontend_check(self,x):
        import kaldi_native_fbank as knf
        opts=knf.FbankOptions()
        opts.frame_opts.dither=0
        opts.frame_opts.snip_edges=False
        opts.mel_opts.num_bins=80
        opts.mel_opts.high_freq=-400
        fb=knf.OnlineFbank(opts)
        fb.accept_waveform(16000,F.pad(x.detach().cpu(),(0,4800)).tolist())
        native=torch.from_numpy(np.stack([fb.get_frame(i) for i in range(fb.num_frames_ready)]))
        ours=self.features(x).detach().cpu()
        if ours.shape!=native.shape or not torch.allclose(ours,native,atol=3e-3,rtol=2e-4):
            raise ValueError(f'Icefall native fbank mismatch: {ours.shape} {native.shape}; max={float((ours-native).abs().max())}')
        return {'passed':True,'max_abs_error':float((ours-native).abs().max()),'native_reference':'kaldi-native-fbank OnlineFbank; input_finished not called'}

    def encode(self,x):
        f=self.features(x)
        states=self.model.encoder.get_init_states(device=x.device)
        out=[]
        for start in range(0,f.shape[0]-self.window+1,self.chunk):
            y,n,states=self.model.encoder(f[start:start+self.window][None],torch.tensor([self.window],device=x.device,dtype=torch.int32),states)
            out.append(y[:,:int(n[0])])
        return torch.cat(out,dim=1)

    def tokens(self,text):
        return [self.vocab[p] for p in self.sp.encode(normalize(text),out_type=str)]

    def validate_target(self,x,text):
        super().validate_target(x,text)
        ids=self.tokens(text)
        if not ids or self.vocab['<unk>'] in ids:raise ValueError('Unknown token in Icefall target')

    def loss(self,x,text):
        labels=self.tokens(text)
        enc=self.encode(x)
        context=torch.tensor([[self.blank]+labels],device=x.device)
        dec=self.model.decoder(context,True)
        logits=self.model.joiner(enc[:,:,None,:],dec[:,None,:,:])
        return torchaudio.functional.rnnt_loss(logits.cpu(),torch.tensor([labels],dtype=torch.int32),
                    torch.tensor([enc.shape[1]],dtype=torch.int32),torch.tensor([len(labels)],dtype=torch.int32),
                    blank=self.blank,reduction='sum').to(x.device)

    @torch.no_grad()
    def decode(self,x):
        enc=self.encode(x)[0]
        hyp=[self.blank]*self.context
        dec=self.model.decoder(torch.tensor([hyp],device=x.device),False).squeeze(1)
        for frame in enc:
            token=int(self.model.joiner(frame[None],dec).argmax(-1))
            if token!=self.blank:
                hyp.append(token)
                dec=self.model.decoder(torch.tensor([hyp[-self.context:]],device=x.device),False).squeeze(1)
        return ''.join(self.reverse_vocab[i] for i in hyp[self.context:]).replace('▁',' ').strip()

    def metadata(self):
        return {**super().metadata(),'implementation':'autograd through unfrozen streaming JIT operations',
                'chunk_feature_frames':self.chunk,'window_feature_frames':self.window,
                'tail_padding_seconds':.3,'decode':'native-algorithm greedy max_sym_per_frame=1',
                'loss':'torchaudio CPU RNNT with differentiable device copy',
                'threat':'full waveform available; cache-preserving streamed encoder; caches reset each utterance'}
