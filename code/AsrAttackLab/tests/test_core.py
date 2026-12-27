from pathlib import Path

import torch

from asr_attack_lab.audio import epsilon_for, load_audio, pcm_project, save_audio
from asr_attack_lab.attack import pgd
from asr_attack_lab.metrics import normalize, score
from asr_attack_lab.data import select


def test_pcm_budget_survives_roundtrip(tmp_path):
    clean=torch.tensor([-32768,-231,0,209,32767],dtype=torch.float32)/32768
    eps=1.9/32768
    adv=clean+torch.tensor([-1,-1,1,1,1.])*eps*2
    saved=save_audio(tmp_path/'x.wav',adv,clean,eps)
    assert torch.equal(saved,pcm_project(adv,clean,eps))
    assert float((saved-clean).abs().max())<=eps
    assert saved.shape==clean.shape


def test_wer_and_normalization():
    assert normalize(" It's, a TEST! ")=="IT'S A TEST"
    s=score('A B C','A D C E')
    assert s['word_errors']==2 and s['reference_words']==3
    assert score('a b','A B')['exact']


def test_nested_stratified_selection():
    rows=[{'id':str(i),'duration':2+(i%60)/10,'speaker_id':i%7} for i in range(210)]
    assert select(rows,20,4)==select(rows,100,4)[:20]
    assert len({r['id'] for r in select(rows,100,4)})==100


class ToyAdapter:
    # Diagnostic only; never registered as an ASR model or used in coverage/results.
    def validate_target(self,x,text):pass
    def loss(self,x,text):return (x.mean()-(.15 if text=='TARGET' else .1)).square()
    def decode(self,x):return 'TARGET' if x.mean()>.105 else 'SOURCE'


def test_attack_direction_and_saved_file(tmp_path):
    clean=torch.full((160,),3277/32768)
    row={'id':'toy','speaker_id':'test','text':'SOURCE','target':'TARGET','audio':'unit-test','audio_sha256':'test'}
    cfg={'steps':20,'epsilon_db':-6,'alpha_divisor':10,'seed':1,'decode_every':5,'direction':'targeted'}
    r=pgd(ToyAdapter(),clean,row,cfg,tmp_path)
    assert r['saved_file_verified'] and r['target_score']['exact']
    assert float((load_audio(tmp_path/'adversarial.wav')-clean).abs().max())<=epsilon_for(clean,-6)
