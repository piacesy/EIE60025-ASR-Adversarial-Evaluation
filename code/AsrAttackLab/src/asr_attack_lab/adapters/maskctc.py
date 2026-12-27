from pathlib import Path
import inspect
import textwrap
import types

import numpy as np
import torch
import yaml

from .base import Adapter
from .espnet import EspnetAdapter
from ..metrics import normalize


class MaskCtcAdapter(EspnetAdapter):
    def __init__(self,spec,device):
        Adapter.__init__(self,spec,device)
        from espnet2.bin.asr_inference_maskctc import Speech2Text
        root=Path(spec['local_path'])
        config=next(root.glob('exp/*/config.yaml'))
        weights=next(root.glob('exp/*/*.pth'))
        state=torch.load(weights,map_location='cpu',weights_only=True)
        mean=state['normalize.mean'].double().numpy()
        std=state['normalize.std'].double().numpy()
        # The hub omitted feats_stats.npz, but exact normalization buffers are
        # stored in the trained state dict. Reconstruct only the loader input;
        # strict state loading restores those original buffers unchanged.
        stats=root/'normalization_from_checkpoint.npz'
        np.savez(stats,count=1.,sum=mean,sum_square=mean*mean+std*std)
        cfg=yaml.safe_load(config.read_text())
        cfg['normalize_conf']['stats_file']=str(stats.relative_to(Path.cwd())) if stats.is_relative_to(Path.cwd()) else str(stats)
        patched=root/'local_config.yaml'
        patched.write_text(yaml.safe_dump(cfg))
        self.native=Speech2Text(asr_train_config=str(patched),asr_model_file=str(weights),device=device,
                                maskctc_n_iterations=10,maskctc_threshold_probability=.99)
        # ESPnet 202304 creates this temporary on CPU and indexes it using GPU
        # indices. Patch only its device, retaining the native iterative algorithm.
        import espnet2.asr.maskctc_model as native_module
        method=textwrap.dedent(inspect.getsource(native_module.MaskCTCInference.forward))
        old='probs_hat = torch.from_numpy(numpy.array(probs_hat))'
        if method.count(old)!=1:raise RuntimeError('Review MaskCTC compatibility patch for this ESPnet version')
        method=method.replace(old,old+'.to(enc_out.device)')
        scope=dict(vars(native_module))
        exec(compile(method,'<espnet-maskctc-device-fix>','exec'),scope)
        self.native.s2t.forward=types.MethodType(scope['forward'],self.native.s2t)
        self.model=self.native.asr_model
        self.model.error_calculator=None
        self.freeze()
        torch.testing.assert_close(self.model.normalize.mean.cpu(),state['normalize.mean'],rtol=0,atol=0)
        torch.testing.assert_close(self.model.normalize.std.cpu(),state['normalize.std'],rtol=0,atol=0)

    def loss(self,x,text):
        ids=torch.tensor(self.tokens(text),device=x.device)[None]
        length=torch.tensor([ids.shape[1]],device=x.device)
        enc,n=self.model.encode(x[None],torch.tensor([x.numel()],device=x.device))
        ctc,_=self.model._calc_ctc_loss(enc,n,ids,length)
        masked=torch.full_like(ids,self.model.mask_token)
        prediction,_=self.model.decoder(enc,n,masked,length)
        mlm=self.model.criterion_mlm(prediction,ids)
        return self.model.ctc_weight*ctc+(1-self.model.ctc_weight)*mlm

    def metadata(self):
        return {**Adapter.metadata(self),'training_corpus':'WSJ; evaluated on LibriSpeech as a separate domain condition',
                'loss_ctc_weight':self.model.ctc_weight,'mlm_objective':'deterministic fully masked target reconstruction',
                'decoder':'native iterative MaskCTC','iterations':10,'confidence_threshold':.99,
                'compatibility_patch':'move temporary probs_hat to enc_out.device in ESPnet 202304',
                'normalization':'exact mean/std restored from checkpoint buffers; no test fitting'}
