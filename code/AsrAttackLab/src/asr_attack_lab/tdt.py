"""Exact single-example TDT path sum with a CPU forward/backward VJP.

Transition convention matches NeMo TDTLossPytorch: zero-duration blanks are
forbidden; termination is a positive-duration blank at (T, U). No path pruning.
Reference: NVIDIA-NeMo/Speech nemo/collections/asr/losses/rnnt_pytorch.py.
"""
import numpy as np
import torch


class _TdtPaths(torch.autograd.Function):
    @staticmethod
    def forward(ctx, token, blank, duration, durations):
        a=token.detach().double().cpu().numpy()
        b=blank.detach().double().cpu().numpy()
        d=duration.detach().double().cpu().numpy()
        T,U=a.shape
        alpha=np.full((T+1,U+1),-np.inf)
        alpha[0,0]=0

        def arcs(t,u):
            for k,step in enumerate(durations):
                v=t+step
                if step>0 and (v<T or (v==T and u==U)):
                    yield v,u,k,False,b[t,u]+d[t,u,k]
                if u<U and v<T:
                    yield v,u+1,k,True,a[t,u]+d[t,u,k]

        for t in range(T):
            for u in range(U+1):
                for v,w,k,is_token,weight in arcs(t,u):
                    alpha[v,w]=np.logaddexp(alpha[v,w],alpha[t,u]+weight)
        z=alpha[T,U]
        if not np.isfinite(z):
            raise ValueError("No valid TDT path")
        beta=np.full_like(alpha,-np.inf)
        beta[T,U]=0
        ga,gb,gd=np.zeros_like(a),np.zeros_like(b),np.zeros_like(d)
        for t in range(T-1,-1,-1):
            for u in range(U,-1,-1):
                for v,w,k,is_token,weight in arcs(t,u):
                    beta[t,u]=np.logaddexp(beta[t,u],weight+beta[v,w])
                    posterior=np.exp(alpha[t,u]+weight+beta[v,w]-z)
                    if is_token:ga[t,u]-=posterior
                    else:gb[t,u]-=posterior
                    gd[t,u,k]-=posterior
        ctx.save_for_backward(torch.as_tensor(ga,device=token.device,dtype=token.dtype),
                              torch.as_tensor(gb,device=blank.device,dtype=blank.dtype),
                              torch.as_tensor(gd,device=duration.device,dtype=duration.dtype))
        return token.new_tensor(-z)

    @staticmethod
    def backward(ctx, grad):
        return *(x*grad for x in ctx.saved_tensors),None


def tdt_loss(logits, targets, blank, durations, sigma=0.0):
    if logits.shape[0]!=1 or targets.shape[0]!=1:
        raise ValueError("TDT VJP currently supports batch size 1")
    n=len(durations)
    lp=logits[0,...,:-n].log_softmax(-1)-sigma
    ld=logits[0,...,-n:].log_softmax(-1)
    U=targets.shape[1]
    if lp.shape[1]!=U+1:
        raise ValueError("Prediction sequence must include initial blank")
    selected=lp[:,:U].gather(-1,targets[0][None,:,None].expand(lp.shape[0],-1,1)).squeeze(-1)
    return _TdtPaths.apply(selected,lp[...,blank],ld,tuple(durations))
