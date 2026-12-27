"""Static, exportable figures for the completed Common20 method comparison."""
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from asr_attack_lab.io import ROOT


def main():
    folder=ROOT/"reports/paper_methods_common20"
    report=json.loads((folder/"summary.json").read_text())
    groups={(r["method"],r["direction"]):r for r in report["source"]}
    plt.rcParams.update({"font.size":10,"pdf.fonttype":42,"axes.spines.top":False,"axes.spines.right":False})
    fig,ax=plt.subplots(1,2,figsize=(11,4),layout="constrained")
    methods=["PGD","PGD+ARO","C&W","C&W+ARO"]
    vals=[100*groups[m,"targeted"]["target_hits"]/20 for m in methods]
    bars=ax[0].bar(methods,vals,color=["#4c78a8","#f58518","#72b7b2","#e45756"])
    ax[0].bar_label(bars,labels=[f"{round(v/5)}/20" for v in vals],padding=4)
    ax[0].set(ylim=(0,110),ylabel="Exact target success (%)",title="A03: targeted attacks")
    methods=["PGD","PGD+scaling","FLAMA"]
    vals=[groups[m,"untargeted"]["mean_snr"] for m in methods]
    bars=ax[1].bar(methods,vals,color=["#4c78a8","#54a24b","#b279a2"])
    ax[1].bar_label(bars,fmt="%.1f dB",padding=4)
    ax[1].set(ylim=(0,max(vals)*1.2),ylabel="Mean SNR (dB; larger = less noise)",title="A03: untargeted attacks")
    for i,m in enumerate(methods):
        ax[1].text(i,1.5,f"WER worse: {groups[m,'untargeted']['wer_worse']}/20",ha="center",fontsize=8)
    fig.savefig(folder/"source_comparison.pdf");fig.savefig(folder/"source_comparison.png",dpi=180);plt.close(fig)
    pairs=[r for r in report["paired"] if r["receiver"]!="A03"]
    receivers=sorted({r["receiver"] for r in pairs})
    if not receivers:return
    fig,ax=plt.subplots(figsize=(12,4.5),layout="constrained");pos=np.arange(len(receivers))
    for offset,(a,b,color) in zip([-.19,.19],[("C&W+ARO","C&W","#e45756"),("PGD+ARO","PGD","#f58518")]):
        values=[next(r["delta_wer"] for r in pairs if r["candidate"]==a and r["baseline"]==b and r["receiver"]==dst) for dst in receivers]
        y=np.array([v["mean"]*100 for v in values]);ci=np.array([v["ci95"] for v in values]).T*100
        ax.bar(pos+offset,y,.36,label=f"{a} minus {b}",color=color,yerr=np.maximum(0,np.vstack((y-ci[0],ci[1]-y))),capsize=2)
    ax.axhline(0,color="#444",linewidth=.8)
    ax.set(xticks=pos,xticklabels=receivers,ylabel="Paired change in macro WER (percentage points)",
           title="Transfer to 12 receivers: ARO-W2V-mean effect (95% paired bootstrap intervals)")
    ax.legend(frameon=False)
    fig.savefig(folder/"transfer_comparison.pdf");fig.savefig(folder/"transfer_comparison.png",dpi=180)


if __name__=="__main__":main()
