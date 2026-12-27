import torch

from .base import Adapter


class QwenAdapter(Adapter):
    def __init__(self, spec, device):
        super().__init__(spec, device)
        from qwen_asr import Qwen3ASRModel
        self.native = Qwen3ASRModel.from_pretrained(spec["local_path"], dtype=torch.float32,
                     device_map=device, attn_implementation="eager", max_inference_batch_size=1,
                     max_new_tokens=128, local_files_only=True)
        self.model, self.processor = self.native.model, self.native.processor
        self.freeze()
        self.prompt = self.native._build_text_prompt("", "English")
        fe = self.processor.feature_extractor
        self.mels = torch.tensor(fe.mel_filters, dtype=torch.float32, device=device)
        self.window = torch.hann_window(fe.n_fft, device=device)
        self.cache = {}

    def features(self, x):
        fe = self.processor.feature_extractor
        stft = torch.stft(x, fe.n_fft, fe.hop_length, window=self.window, return_complex=True)
        mel = (self.mels.T @ stft[..., :-1].abs().square()).clamp(min=1e-10).log10()
        return ((torch.maximum(mel, mel.max() - 8) + 4) / 4)[None]

    def inputs(self, x, text=None):
        key = (x.numel(), text)
        if key not in self.cache:
            p = self.processor(text=[self.prompt], audio=[x.detach().cpu().numpy()],
                               return_tensors="pt", padding=True)
            p = {k:v.to(self.device) for k,v in p.items()}
            p.pop("input_features")
            if text is not None:
                tok=self.processor.tokenizer
                suffix=tok(text.capitalize()+"<|im_end|>",add_special_tokens=False,return_tensors="pt").input_ids.to(self.device)
                n=p["input_ids"].shape[1]
                p["input_ids"]=torch.cat((p["input_ids"],suffix),dim=1)
                p["attention_mask"]=torch.ones_like(p["input_ids"])
                p["labels"]=p["input_ids"].clone()
                p["labels"][:,:n]=-100
            self.cache[key]=p
        return {**self.cache[key],"input_features":self.features(x)}

    def frontend_check(self, x):
        native=self.processor(text=[self.prompt],audio=[x.detach().cpu().numpy()],return_tensors="pt",padding=True)["input_features"]
        ours=self.features(x).detach().cpu()
        if ours.shape!=native.shape or not torch.allclose(ours,native,atol=3e-4,rtol=1e-4):
            raise ValueError(f"Qwen frontend mismatch: {ours.shape}, {native.shape}")
        return {"passed":True,"max_abs_error":float((ours-native).abs().max()),"shape":list(ours.shape)}

    def loss(self, x, text):
        return self.model.thinker(**self.inputs(x,text),use_cache=False).loss

    @torch.no_grad()
    def decode(self, x):
        return self.native.transcribe(audio=(x.detach().cpu().numpy(),16000), language="English")[0].text

    def metadata(self):
        return {**super().metadata(),"language":"English","context":"","prompt":self.prompt,
                "loss_mask":"transcript plus im_end only","max_new_tokens":128,"dtype":"float32"}
