import torch


class IntegrationBlocked(RuntimeError):
    pass


class Adapter:
    def __init__(self, spec, device):
        self.spec, self.device = spec, torch.device(device)

    def freeze(self):
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)

    def metadata(self):
        public = {key: value for key, value in self.spec.items() if key != "local_path"}
        return {**public, "device": str(self.device), "torch": torch.__version__,
                "gradient_mode": "native_autograd"}

    def validate_target(self, x, text):
        if not text.strip():
            raise ValueError("empty target")

    def frontend_check(self, x):
        raise IntegrationBlocked("Native/differentiable frontend comparison not implemented")
