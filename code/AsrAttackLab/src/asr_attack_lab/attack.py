import time

import torch

from .audio import epsilon_for, pcm_project, perturbation, project, save_audio
from .io import write_json, write_jsonl
from .metrics import score


def candidate_key(clean, adv, transcript, reference, target, targeted):
    m = score(target if targeted else reference, transcript)
    d = perturbation(clean, adv)
    if targeted:
        return (0 if m["exact"] else 1, 0 if m["exact"] else m["cer"],
                0 if m["exact"] else m["wer"], d["linf"], d["rms"])
    return (-m["wer"], -m["cer"], d["rms"])


def pgd(adapter, clean, row, cfg, out):
    out.mkdir(parents=True, exist_ok=True)
    eps = epsilon_for(clean, cfg["epsilon_db"])
    targeted = cfg["direction"] == "targeted"
    objective = row["target"] if targeted else row["text"]
    adapter.validate_target(clean, objective)
    gen = torch.Generator(device="cpu").manual_seed(cfg["seed"])
    noise = (torch.rand(clean.shape, generator=gen) * 2 - 1).to(clean.device) * eps
    x = project(clean + noise, clean, eps).detach()
    best, best_key, best_text, best_step = clean.clone(), None, "", 0
    curve, candidates = [], []
    started = time.monotonic()
    clean_text = adapter.decode(clean)

    def consider(wave, step):
        nonlocal best, best_key, best_text, best_step
        q = pcm_project(wave, clean, eps)
        text = adapter.decode(q)
        key = candidate_key(clean, q, text, row["text"], row["target"], targeted)
        candidates.append({"step": step, "text": text, "key": list(key)})
        if best_key is None or key < best_key:
            best, best_key, best_text, best_step = q.detach().clone(), key, text, step

    consider(clean, -1)
    consider(x, 0)
    noise_text = candidates[-1]["text"]
    for step in range(1, cfg["steps"] + 1):
        x = x.detach().requires_grad_(True)
        loss = adapter.loss(x, objective)
        if not torch.isfinite(loss):
            raise FloatingPointError(f"nonfinite loss at {step}")
        grad, = torch.autograd.grad(loss, x)
        if not torch.isfinite(grad).all() or not torch.any(grad != 0):
            raise FloatingPointError(f"invalid waveform gradient at {step}")
        with torch.no_grad():
            x = project(x + (-1 if targeted else 1) * eps / cfg["alpha_divisor"] * grad.sign(), clean, eps)
        curve.append({"step": step, "loss": float(loss.detach()), "gradient_l2": float(grad.norm()),
                      "elapsed_seconds": time.monotonic() - started})
        if step % cfg["decode_every"] == 0 or step == cfg["steps"]:
            consider(x, step)
            write_jsonl(out / "curve.jsonl", curve)
            write_json(out / "progress.json", {"step": step, "steps": cfg["steps"], "best_text": best_text,
                                               "elapsed_seconds": time.monotonic() - started})
    saved = save_audio(out / "adversarial.wav", best, clean, eps)
    final_text = adapter.decode(saved)
    if final_text != best_text:
        raise RuntimeError("Saved-file decoder is not deterministic")
    result = {"id": row["id"], "speaker_id": row["speaker_id"], "reference": row["text"],
              "target": row["target"], "source_audio": row["audio"], "audio_sha256": row["audio_sha256"],
              "clean_text": clean_text, "noise_text": noise_text, "adversarial_text": final_text,
              "clean": score(row["text"], clean_text), "noise": score(row["text"], noise_text),
              "adversarial": score(row["text"], final_text), "target_score": score(row["target"], final_text),
              "epsilon": eps, "perturbation": perturbation(clean, saved), "best_step": best_step,
              "elapsed_seconds": time.monotonic() - started, "config": cfg,
              "status": "completed", "saved_file_verified": True}
    result["untargeted_success"] = result["adversarial"]["wer"] > result["clean"]["wer"]
    write_jsonl(out / "curve.jsonl", curve)
    write_jsonl(out / "candidates.jsonl", candidates)
    write_json(out / "result.json", result)
    return result
