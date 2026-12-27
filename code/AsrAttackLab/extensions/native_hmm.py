"""Native English HMM decoders for transcript-only and transfer experiments."""
import importlib.metadata
import json
from pathlib import Path

import numpy as np

from asr_attack_lab.io import ROOT, digest
from asr_attack_lab.metrics import normalize


class NativeHmm:
    def __init__(self, model_id):
        self.model_id = model_id
        if model_id == 'A01':
            from pocketsphinx import Decoder, get_model_path
            self.decoder_class = Decoder
            self.options = {'samprate': 16000, 'cmn': 'batch', 'dither': False, 'loglevel': 'ERROR'}
            self.lexicon = Decoder(**self.options)
            self.config = json.loads(self.lexicon.config.dumps())
            self.model_path = Path(get_model_path())
            self.model_name = 'PocketSphinx packaged en-us GMM-HMM'
            self.version = importlib.metadata.version('pocketsphinx')
        elif model_id == 'A02':
            from vosk import Model, SetLogLevel
            SetLogLevel(-1)
            self.model_path = ROOT / 'assets/models/A02Vosk/vosk-model-small-en-us-0.15'
            self.model = Model(str(self.model_path))
            self.config = {p.name: p.read_text() for p in (self.model_path / 'conf').glob('*.conf')}
            self.model_name = 'vosk-model-small-en-us-0.15 (Kaldi neural HMM)'
            self.version = importlib.metadata.version('vosk')
        else:
            raise ValueError(model_id)

    def metadata(self):
        return {'id': self.model_id, 'model': self.model_name, 'package_version': self.version,
                'config': self.options if self.model_id=='A01' else self.config, 'gradient_mode': 'none',
                'access': 'transcript_only', 'adapter_sha256': digest(__file__),
                'utterance_state': 'new native decoder/recognizer for every waveform'}

    def unknown_words(self, text):
        words = normalize(text).lower().split()
        if self.model_id == 'A01':
            return [w for w in words if self.lexicon.lookup_word(w) is None]
        return [w for w in words if self.model.vosk_model_find_word(w) < 0]

    def decode(self, x):
        pcm = np.rint(x.detach().cpu().numpy() * 32768).clip(-32768, 32767).astype('<i2').tobytes()
        if self.model_id == 'A01':
            d = self.decoder_class(**self.options)
            d.start_utt(); d.process_raw(pcm, False, True); d.end_utt()
            h = d.hyp()
            return h.hypstr if h else ''
        from vosk import KaldiRecognizer
        d = KaldiRecognizer(self.model, 16000)
        # Short clips are processed as a single utterance, without endpoint resets.
        d.AcceptWaveform(pcm)
        return json.loads(d.FinalResult()).get('text', '')
