import torch

from asr_attack_lab.paper_attacks import frame_gate, frame_margins, ObjectiveAdapter


def test_ctc_competitors_exclude_blank_even_when_blank_wins():
    logits=torch.tensor([[10.,5.,3.],[10.,5.,3.]],requires_grad=True)
    margins=frame_margins(logits,torch.tensor([1,0]),blank=0)
    torch.testing.assert_close(margins,torch.tensor([2.,5.]))
    margins.sum().backward()
    assert torch.isfinite(logits.grad).all()
    assert logits.grad[0,0]==0


def test_gate_warmup_and_floor_at_extreme_margins():
    cfg=dict(topk=5,softmin_beta=10.,gate_kappa=1.,warmup=20,gate_floor=.05)
    margins=torch.tensor([-100.,-200.],requires_grad=True)
    assert float(frame_gate(margins,0,cfg).detach())==1
    torch.testing.assert_close(frame_gate(margins,20,cfg),torch.tensor(.05))
    frame_gate(margins,10,cfg).backward()
    assert torch.isfinite(margins.grad).all()


def test_ctc_aro_zero_weight_preserves_baseline_loss_and_gradient():
    from types import SimpleNamespace
    class Model:
        config=SimpleNamespace(pad_token_id=0)
        def __call__(self,x,output_hidden_states=False):
            logits=torch.stack((x,-x,x*.3),-1)
            return SimpleNamespace(logits=logits,hidden_states=(logits,logits))
    class Adapter:
        model=Model()
        def features(self,x): return x[None]
        def tokens(self,text): return [1,2]
    base=Adapter()
    plain=ObjectiveAdapter(base)
    aro=ObjectiveAdapter(base,torch.ones(7),beta=0.)
    x=torch.linspace(-1,1,9,requires_grad=True)
    a,b=plain.loss(x,"AB"),aro.loss(x,"AB")
    torch.testing.assert_close(a,b)
    torch.testing.assert_close(torch.autograd.grad(a,x)[0],torch.autograd.grad(b,x)[0])
