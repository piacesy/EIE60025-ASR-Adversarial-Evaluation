"""Independent frozen speech representations attached to native ASR losses.

The representation model is NOT the attacked recognizer. ARO uses a separately
recorded target recording and temporal mean pooling, an explicit adaptation of
Jin et al. (2025). No recognizer is converted to a CTC objective here.
"""
import importlib.metadata
import json

import torch
import torch.nn.functional as F

from .io import ROOT


class Representation:
    def __init__(self, name, device, layer=1):
        from transformers import AutoFeatureExtractor, AutoModel
        self.name, self.layer = name, layer
        path = ROOT / "assets/representations" / name
        self.asset = json.loads((path / "asset_revision.json").read_text())
        self.frontend = AutoFeatureExtractor.from_pretrained(path, local_files_only=True)
        self.model = AutoModel.from_pretrained(path, local_files_only=True,
                                             attn_implementation="eager").to(device).eval()
        self.model.requires_grad_(False)
        self.original_layers = len(self.model.encoder.layers)
        self.prefix_check = None

    def features(self, x):
        if self.frontend.do_normalize:
            x = (x - x.mean()) / (x.var(unbiased=False) + 1e-7).sqrt()
        return x[None]

    def embedding(self, x):
        h = self.model(self.features(x), output_hidden_states=True).hidden_states[self.layer]
        return h.float().mean(dim=1)

    def qualify_prefix(self, x, target):
        """Check early exit against the full encoder, both value and input VJP."""
        native = self.frontend(x.detach().cpu().numpy(), sampling_rate=16000,
                               return_tensors="pt").input_values
        ours = self.features(x).detach().cpu()
        if not torch.allclose(native, ours, atol=3e-5, rtol=1e-4):
            raise ValueError("Representation frontend mismatch")
        with torch.no_grad():
            t = self.embedding(target).detach()
        z = x.detach().requires_grad_(True)
        e = self.embedding(z)
        loss = 1 - F.cosine_similarity(e, t, dim=-1).mean()
        g, = torch.autograd.grad(loss, z)
        self.model.encoder.layers = torch.nn.ModuleList(list(self.model.encoder.layers)[:self.layer])
        z2 = x.detach().requires_grad_(True)
        e2 = self.embedding(z2)
        l2 = 1 - F.cosine_similarity(e2, t, dim=-1).mean()
        g2, = torch.autograd.grad(l2, z2)
        if not torch.allclose(e, e2, atol=2e-5, rtol=2e-4):
            raise ValueError("Prefix representation differs from full encoder")
        if not torch.allclose(g, g2, atol=2e-5, rtol=2e-3):
            raise ValueError("Prefix input gradient differs from full encoder")
        if not torch.isfinite(g2).all() or g2.norm() <= 0:
            raise ValueError("Invalid representation gradient")
        direction = g2.detach() * (x.abs() > x.abs().max() * .1)
        direction = direction / direction.abs().max()
        analytic = float((g2 * direction).sum())
        checks = []
        for step in [1e-4, 1e-5, 1e-6]:
            with torch.no_grad():
                a = 1 - F.cosine_similarity(self.embedding(x + step * direction), t).mean()
                b = 1 - F.cosine_similarity(self.embedding(x - step * direction), t).mean()
            fd = float((a - b) / (2 * step))
            checks.append(dict(h=step, analytic=analytic, finite_difference=fd,
                               relative_error=abs(fd-analytic)/max(abs(fd),abs(analytic),1e-8)))
        if min(c['relative_error'] for c in checks) > .25:
            raise ValueError(f"Representation directional derivative disagreement: {checks}")
        self.prefix_check = dict(frontend_max_abs=float((native-ours).abs().max()),
                                 embedding_max_abs=float((e-e2).abs().max().detach()),
                                 gradient_max_abs=float((g-g2).abs().max()), directional_checks=checks,
                                 passed=True, original_layers=self.original_layers, executed_layers=self.layer)
        return self.prefix_check

    def metadata(self):
        return dict(name=self.name, asset=self.asset, layer=self.layer, pooling="temporal_mean",
                    transformers=importlib.metadata.version("transformers"),
                    attention="eager", convolution="native torch Conv1d; frozen parameters",
                    input_normalization="native feature-extractor mean/variance", prefix_check=self.prefix_check)


class AroAdapter:
    def __init__(self, base, representation=None, beta=0., target=None):
        self.base, self.representation, self.beta = base, representation, beta
        self.trace = []
        self.target = None
        if beta:
            if representation is None or target is None:
                raise ValueError("Nonzero ARO needs an extractor and target recording")
            with torch.no_grad():
                self.target = representation.embedding(target).detach()

    def __getattr__(self, key):
        return getattr(self.base, key)

    def representation_loss(self, x):
        return 1 - F.cosine_similarity(self.representation.embedding(x), self.target, dim=-1).mean()

    def loss(self, x, text):
        native = self.base.loss(x, text)
        if not self.beta:
            return native
        acoustic = self.representation_loss(x)
        total = native + self.beta * acoustic
        self.trace.append(dict(step=len(self.trace)+1, native_loss=float(native.detach()),
                               representation_loss=float(acoustic.detach()), beta=self.beta))
        return total
