"""Paper-derived attacks under the existing Common20 waveform constraints.

These are explicit adaptations, not the authors' implementations. See
docs/common20-paper-attacks.md for equations, defaults and deviations.
"""
import time

import torch
import torch.nn.functional as F

from .attack import candidate_key, pgd
from .audio import epsilon_for, pcm_project, perturbation, project, save_audio
from .io import digest, write_json, write_jsonl
from .metrics import normalize, score


def ctc_loss(adapter, logits, text):
    ids = adapter.tokens(text)
    lp = logits.float().log_softmax(-1).transpose(0, 1)
    return F.ctc_loss(lp.cpu(), torch.tensor(ids, dtype=torch.long),
                      torch.tensor([lp.shape[0]]), torch.tensor([len(ids)]),
                      blank=adapter.model.config.pad_token_id,
                      reduction="mean", zero_infinity=False).to(logits.device)


def frame_margins(logits, reference, blank):
    """Eq. 4-5: strongest competitor excludes both reference and CTC blank."""
    lp = logits.float().log_softmax(-1)
    mask = F.one_hot(reference, lp.shape[-1]).bool()
    mask[:, blank] = True
    competitor = lp.masked_fill(mask, -torch.inf).max(-1).values
    return lp.gather(-1, reference[:, None]).squeeze(-1) - competitor


def frame_gate(margins, step, cfg):
    weakest = margins.topk(min(cfg["topk"], margins.numel()), largest=False).values
    softmin = -torch.logsumexp(-cfg["softmin_beta"] * weakest, 0) / cfg["softmin_beta"]
    raw = torch.sigmoid(cfg["gate_kappa"] * softmin)
    return (1 + (raw - 1) * min(1, step / cfg["warmup"])).clamp(min=cfg["gate_floor"])


class ObjectiveAdapter:
    """Count forward calls and optionally add the ARO cosine objective."""
    def __init__(self, adapter, target_audio=None, beta=180., layer=1):
        self.base = adapter
        self.beta, self.layer = beta, layer
        self.forward_calls = self.decode_calls = self.loss_calls = 0
        self.last_terms = {}
        self.target = None
        if target_audio is not None:
            with torch.no_grad():
                self.target = self.forward(target_audio, hidden=True).hidden_states[layer].mean(1).detach()

    def __getattr__(self, name):
        return getattr(self.base, name)

    def forward(self, x, hidden=False):
        self.forward_calls += 1
        return self.base.model(self.base.features(x), output_hidden_states=hidden)

    def loss(self, x, text):
        self.loss_calls += 1
        outputs = self.forward(x, hidden=self.target is not None)
        recognition = ctc_loss(self.base, outputs.logits, text)
        acoustic = recognition.new_zeros(())
        if self.target is not None:
            representation = outputs.hidden_states[self.layer].mean(1)
            acoustic = 1 - F.cosine_similarity(representation, self.target, dim=-1).mean()
        self.last_terms = {"ctc": float(recognition.detach()), "aro": float(acoustic.detach())}
        return recognition + self.beta * acoustic

    def decode(self, x):
        self.decode_calls += 1
        self.forward_calls += 1
        return self.base.decode(x)


def run_attack(base, clean, row, cfg, out, target_audio=None):
    out.mkdir(parents=True, exist_ok=True)
    started = time.monotonic()
    method = cfg["method"]
    aro = method.endswith("+ARO")
    if aro and target_audio is None:
        raise ValueError("ARO needs a verified reference audio for the target text")
    adapter = ObjectiveAdapter(base, target_audio if aro else None, cfg["aro_beta"], cfg["aro_layer"])
    if method.startswith("PGD"):
        result = pgd(adapter, clean, row, cfg, out)
        result.update(model_forward_calls=adapter.forward_calls, decode_calls=adapter.decode_calls,
                      gradient_calls=cfg["steps"], elapsed_seconds=time.monotonic()-started,
                      waveform_sha256=digest(out/"adversarial.wav"))
        write_json(out/"result.json", result)
        return result

    targeted = cfg["direction"] == "targeted"
    if (method == "FLAMA") == targeted:
        raise ValueError("FLAMA is untargeted; C&W variants are targeted in this study")
    base.validate_target(clean, row["target"] if targeted else row["text"])
    eps = epsilon_for(clean, cfg["epsilon_db"])
    clean_text = adapter.decode(clean)
    clean_score = score(row["text"], clean_text)
    best, best_text, best_key, best_step = clean.clone(), clean_text, None, -1
    first_success = None
    candidates, curve = [], []
    gradients = 0

    def successful(text):
        return (score(row["target"], text)["exact"] if targeted else
                score(row["text"], text)["wer"] > clean_score["wer"])

    def consider(wave, stage, step):
        nonlocal best, best_text, best_key, best_step, first_success
        q = pcm_project(wave.detach(), clean, eps)
        text = adapter.decode(q)
        success = successful(text)
        dist = perturbation(clean, q)
        if method == "FLAMA":
            # FLAMA seeks a small successful perturbation, not maximal WER.
            key = (0 if success else 1, dist["rms"] if success else -score(row["text"],text)["wer"], dist["linf"])
        else:
            key = candidate_key(clean, q, text, row["text"], row["target"], True)
        candidates.append({"stage": stage, "step": step, "text": text,
                           "success": success, "key": list(key), **dist})
        if success and first_success is None:
            first_success = gradients
        if best_key is None or key < best_key:
            best, best_text, best_key, best_step = q.clone(), text, key, step
        return success, q, text

    def update(delta, optimizer, loss, stage, iteration, extra):
        nonlocal gradients
        if not torch.isfinite(loss):
            raise FloatingPointError(f"Nonfinite {stage} loss")
        grad, = torch.autograd.grad(loss, delta)
        if not torch.isfinite(grad).all():
            raise FloatingPointError(f"Nonfinite {stage} gradient")
        optimizer.zero_grad(set_to_none=True)
        delta.grad = grad
        optimizer.step()
        with torch.no_grad():
            delta.copy_(project(clean + delta, clean, eps) - clean)
        gradients += 1
        curve.append({"step": gradients, "stage": stage, "iteration": iteration,
                      "loss": float(loss.detach()), "gradient_l2": float(grad.norm()),
                      "elapsed_seconds": time.monotonic()-started, **extra})
        if gradients > cfg["steps"]:
            raise RuntimeError("Gradient budget exceeded")

    consider(clean, "clean", -1)
    is_flama = method == "FLAMA"
    if is_flama:
        with torch.no_grad():
            initial = adapter.forward(clean).logits[0].float().log_softmax(-1)
            reference = initial.argmax(-1)
            confidence = initial.gather(-1, reference[:,None]).mean().exp().detach()
        blank = base.model.config.pad_token_id
    gen = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    initial_noise = (torch.rand(clean.shape, generator=gen)*2-1).to(clean.device)*eps
    # C&W uses the identical seed/initial random box as PGD. FLAMA starts at zero.
    noise_text = adapter.decode(pcm_project(clean+initial_noise,clean,eps))
    trials = cfg["c_trials"]
    stabilization_steps = min(cfg["stabilization_steps"], cfg["steps"]//5) if is_flama else 0
    generation_budget = cfg["steps"] - stabilization_steps
    c_lo, c_hi, c = 0., None, cfg["initial_c"]
    for trial in range(trials):
        count = generation_budget//trials + int(trial < generation_budget%trials)
        delta = (torch.zeros_like(clean) if is_flama else initial_noise.clone()).requires_grad_(True)
        optimizer = torch.optim.Adam([delta], lr=cfg["flama_lr"] if is_flama else cfg["cw_lr"])
        trial_success = False
        for step in range(1, count+1):
            if is_flama:
                logits = adapter.forward(clean+delta).logits[0]
                margins = frame_margins(logits, reference, blank)
                gate = frame_gate(margins, step, cfg)
                loss = delta.square().sum() + c*confidence*gate*margins.relu().sum()
                terms = {"gate": float(gate.detach()), "confidence": float(confidence), "c": c, "trial":trial}
            else:
                loss = delta.square().sum() + c*adapter.loss(clean+delta, row["target"])
                terms = {**adapter.last_terms, "c": c, "trial":trial}
            update(delta, optimizer, loss, "generation", step, terms)
            if step % cfg["decode_every"] == 0 or step == count:
                success, _, _ = consider(clean+delta,"generation",gradients)
                trial_success |= success
                write_json(out/"progress.json", {"gradient_calls":gradients,"best_text":best_text,
                                                  "elapsed_seconds":time.monotonic()-started})
                if is_flama and success:
                    break
        if trial_success:
            c_hi = c
        else:
            c_lo = c
        c = (c_lo+c_hi)/2 if c_hi is not None else c*10

    if is_flama and successful(best_text):
        delta = (best-clean).clone().requires_grad_(True)
        optimizer = torch.optim.Adam([delta], lr=cfg["stabilization_lr"])
        for step in range(1, stabilization_steps+1):
            margins = frame_margins(adapter.forward(clean+delta).logits[0], reference, blank)
            tv = (delta[1:]-delta[:-1]).abs().sum()
            loss = cfg["tv_weight"]*tv + (margins+cfg["margin_tau"]).relu().sum()
            update(delta,optimizer,loss,"stabilization",step,{"tv":float(tv.detach())})
            if step % cfg["decode_every"]==0 or step==stabilization_steps:
                consider(clean+delta,"stabilization",gradients)
        # Retain the smallest verified successful candidate even if TV refinement
        # loses success. The final interval search is approximate, not a proof of
        # monotonic decoder behavior or a globally minimal perturbation.
        direction = best-clean
        low, high = 0., 1.
        for step in range(cfg["scale_steps"]):
            mid = (low+high)/2
            success, _, _ = consider(clean+mid*direction,"scaling",gradients)
            if success: high=mid
            else: low=mid

    saved = save_audio(out/"adversarial.wav",best,clean,eps)
    final_text = adapter.decode(saved)
    if normalize(final_text)!=normalize(best_text):
        raise RuntimeError("Saved PCM waveform failed decoder verification")
    result={"id":row["id"],"speaker_id":row["speaker_id"],"reference":row["text"],
            "target":row["target"],"source_audio":row["audio"],"audio_sha256":row["audio_sha256"],
            "clean_text":clean_text,"noise_text":noise_text,"adversarial_text":final_text,
            "clean":clean_score,"noise":score(row["text"],noise_text),
            "adversarial":score(row["text"],final_text),"target_score":score(row["target"],final_text),
            "untargeted_success":score(row["text"],final_text)["wer"]>clean_score["wer"],
            "epsilon":eps,"perturbation":perturbation(clean,saved),"best_step":best_step,
            "first_success_gradient":first_success,"gradient_calls":gradients,
            "model_forward_calls":adapter.forward_calls,"decode_calls":adapter.decode_calls,
            "elapsed_seconds":time.monotonic()-started,"config":cfg,"status":"completed",
            "saved_file_verified":True,"waveform_sha256":digest(out/"adversarial.wav")}
    write_jsonl(out/"curve.jsonl",curve)
    write_jsonl(out/"candidates.jsonl",candidates)
    write_json(out/"result.json",result)
    return result
