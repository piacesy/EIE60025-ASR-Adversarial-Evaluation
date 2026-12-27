import torch
from asr_attack_lab.acoustic_aro import AroAdapter


class Native:
    def loss(self,x,text):
        assert text=='native target'
        return (x-2).square().sum()
    def decode(self,x):return 'native decoder'


class Features:
    def embedding(self,x):return torch.stack([x.sum(),x.square().sum()])[None]


def test_zero_weight_preserves_native_gradient_and_decoder():
    x=torch.tensor([.2,.4,.3],requires_grad=True)
    base=Native();wrapped=AroAdapter(base)
    a=base.loss(x,'native target');b=wrapped.loss(x,'native target')
    assert torch.equal(a,b)
    assert torch.equal(torch.autograd.grad(a,x)[0],torch.autograd.grad(b,x)[0])
    assert wrapped.decode(x)=='native decoder'


def test_independent_representation_gradient_is_added_with_fixed_weight():
    x=torch.tensor([.2,.4,.3],requires_grad=True)
    wrapped=AroAdapter(Native(),Features(),.37,torch.tensor([.1,.7,.2]))
    native=wrapped.base.loss(x,'native target');acoustic=wrapped.representation_loss(x)
    ng=torch.autograd.grad(native,x)[0];ag=torch.autograd.grad(acoustic,x)[0]
    total=wrapped.loss(x,'native target');gradient=torch.autograd.grad(total,x)[0]
    assert torch.allclose(gradient,ng+.37*ag)
    assert not wrapped.target.requires_grad
    assert len(wrapped.trace)==1
