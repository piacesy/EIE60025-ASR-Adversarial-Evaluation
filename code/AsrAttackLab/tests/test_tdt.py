import torch

from asr_attack_lab.tdt import tdt_loss


def enumerated(logits,targets,blank,durations):
    lp=logits[0,...,:-len(durations)].log_softmax(-1)
    ld=logits[0,...,-len(durations):].log_softmax(-1)
    T,U=lp.shape[0],targets.shape[1]
    paths=[]
    def visit(t,u,total):
        if t==T:
            if u==U:paths.append(total)
            return
        for k,d in enumerate(durations):
            v=t+d
            if d>0 and (v<T or (v==T and u==U)):
                visit(v,u,total+lp[t,u,blank]+ld[t,u,k])
            if u<U and v<T:
                visit(v,u+1,total+lp[t,u,targets[0,u]]+ld[t,u,k])
    visit(0,0,logits.new_tensor(0))
    return -torch.logsumexp(torch.stack(paths),0)


def test_tdt_loss_and_vjp_against_complete_path_enumeration():
    torch.manual_seed(7)
    for T,U,durations in [(2,1,[0,1]),(3,2,[0,1,2]),(4,1,[1,2])]:
        x=torch.randn(1,T,U+1,4+len(durations),dtype=torch.double,requires_grad=True)
        labels=torch.arange(U)[None]%3
        actual=tdt_loss(x,labels,3,durations)
        expected=enumerated(x,labels,3,durations)
        ga,=torch.autograd.grad(actual,x,retain_graph=True)
        ge,=torch.autograd.grad(expected,x)
        torch.testing.assert_close(actual,expected,atol=1e-10,rtol=1e-10)
        torch.testing.assert_close(ga,ge,atol=1e-10,rtol=1e-10)
