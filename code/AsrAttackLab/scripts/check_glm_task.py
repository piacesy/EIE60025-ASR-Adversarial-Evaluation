"""Qualify a fixed ASR prompt before considering discrete-token attacks."""
import argparse
import re
import sys
from pathlib import Path

import torch
from transformers import AutoModel, AutoTokenizer, WhisperFeatureExtractor

from asr_attack_lab.io import ROOT, read_jsonl, write_json
from asr_attack_lab.audio import load_audio
from asr_attack_lab.metrics import score


def main():
    p=argparse.ArgumentParser();p.add_argument('--device',default='cuda:0');args=p.parse_args()
    sys.path.insert(0,str(ROOT/'assets/code/GlmVoice'))
    from speech_tokenizer.modeling_whisper import WhisperVQEncoder
    from speech_tokenizer.utils import extract_speech_token
    root=ROOT/'assets/models/A11'
    model=AutoModel.from_pretrained(root,trust_remote_code=True,local_files_only=True,
                                   torch_dtype=torch.bfloat16,attn_implementation='eager',low_cpu_mem_usage=True).to(args.device).eval()
    tokenizer=AutoTokenizer.from_pretrained(root,trust_remote_code=True,local_files_only=True)
    encoder=WhisperVQEncoder.from_pretrained(root/'tokenizer',local_files_only=True).eval().to(args.device)
    frontend=WhisperFeatureExtractor.from_pretrained(root/'tokenizer',local_files_only=True)
    prompt='Transcribe the following English speech verbatim. Output only the spoken words, without answering or commenting on them.'
    results=[]
    with torch.cuda.device(args.device),torch.no_grad():
        for r in read_jsonl(ROOT/'manifests/smoke5.jsonl'):
            x=load_audio(r['audio'])
            codes=extract_speech_token(encoder,frontend,[(x[None],16000)])[0]
            audio='<|begin_of_audio|>'+''.join(f'<|audio_{c}|>' for c in codes)+'<|end_of_audio|>'
            text=f'<|system|>\n{prompt}<|user|>\n{audio}<|assistant|>streaming_transcription\n'
            inputs=tokenizer(text,return_tensors='pt').to(args.device)
            ids=model.generate(**inputs,max_new_tokens=160,do_sample=False)
            raw=tokenizer.decode(ids[0,inputs.input_ids.shape[1]:],skip_special_tokens=False)
            transcription=re.sub(r'<\|[^|]*\|>','',raw).strip()
            results.append({'id':r['id'],'reference':r['text'],'raw':raw,'transcription':transcription,'score':score(r['text'],transcription),'audio_tokens':len(codes)})
            write_json(ROOT/'runs/qualification/A11/task_check.json',{'prompt':prompt,'gradient_mode':'none','results':results})
            print(results[-1],flush=True)


if __name__=='__main__':main()
