"""Recompute saved-waveform bounds and SNR with NumPy float64, independent of torch."""
import json
import math

import numpy as np
import soundfile as sf

from asr_attack_lab.io import ROOT, digest, write_json


def main():
    paths=list((ROOT/"runs/methods/formal").glob("*/*/*/*/result.json"))
    paths+=list((ROOT/"runs/methods/postprocessing").glob("*/*/*/result.json"))
    if len(paths)!=140:raise ValueError(f"Expected 140 saved waveforms including controls, got {len(paths)}")
    checks=[]
    for p in sorted(paths):
        r=json.loads(p.read_text());wav=p.parent/"adversarial.wav"
        if digest(wav)!=r["waveform_sha256"] or digest(r["source_audio"])!=r["audio_sha256"]:
            raise ValueError(f"Checksum mismatch: {p}")
        info=sf.info(wav)
        if (info.samplerate,info.channels,info.subtype)!=(16000,1,"PCM_16"):
            raise ValueError(f"Audio format changed: {wav}")
        x,sr=sf.read(r["source_audio"],dtype="float64");y,_=sf.read(wav,dtype="float64")
        if x.shape!=y.shape or sr!=16000:raise ValueError("Length/sample-rate mismatch")
        delta=y-x;linf=float(np.max(np.abs(delta)));rms=float(np.sqrt(np.mean(delta**2)))
        epsilon=float(np.max(np.abs(x)))*10**(-35/20)
        snr=float(10*math.log10(np.sum(x**2)/np.sum(delta**2))) if rms else None
        if linf>epsilon+1e-10:raise ValueError(f"Perturbation bound exceeded: {wav}")
        if abs(linf-r["perturbation"]["linf"])>1e-7 or abs(rms-r["perturbation"]["rms"])>1e-7:
            raise ValueError("Recorded magnitude differs from independent computation")
        saved_snr=r["perturbation"]["snr_db"]
        if (snr is None)!=(saved_snr is None) or (snr is not None and abs(snr-saved_snr)>5e-4):
            raise ValueError("Recorded SNR differs from independent computation")
        checks.append(dict(id=r["id"],method=r["config"]["method"],direction=r["config"]["direction"],
                           waveform_sha256=digest(wav),frames=len(x),linf=linf,rms=rms,snr_db=snr,epsilon=epsilon,passed=True))
    out=ROOT/"reports/paper_methods_common20/waveform_audit.json"
    write_json(out,dict(checked=len(checks),passed=len(checks),script_sha256=digest(__file__),checks=checks))
    print(out,len(checks),"passed")


if __name__=="__main__":main()
