"""Plot vector figures from the exported paper tables. No speech models needed."""
from pathlib import Path
import os
import numpy as np
import matplotlib
matplotlib.use("pdf")
import matplotlib.pyplot as plt
from matplotlib import font_manager as fm
from matplotlib.colors import LinearSegmentedColormap
from analysis import BASE, PAPER, METHODS, SOURCES, RECEIVERS, records

FOLDER = BASE / 'figures'
FOLDER.mkdir(exist_ok=True)
font = Path(os.environ.get("CJK_FONT", ""))
if font.is_file():
    fm.fontManager.addfont(str(font))
    family = fm.FontProperties(fname=str(font)).get_name()
else:
    family = 'Noto Sans CJK SC'
INK = '#18344b'
SLATE = '#42596b'
GRID = '#d5e0e4'
COLORS=['#143b5d','#c26529','#68539e','#008577']
LABELS=['PGD','ARO · wav2vec 2.0','ARO · HuBERT','ARO · WavLM']
plt.rcParams.update({'font.family':['DejaVu Sans',family], 'font.size':9.5, 'pdf.fonttype':3,
                     'text.color':INK,'axes.labelcolor':SLATE,'axes.edgecolor':GRID,'axes.linewidth':.6,
                     'xtick.color':SLATE,'ytick.color':SLATE,'xtick.labelsize':8.5,'ytick.labelsize':8.5,
                     'axes.spines.top':False,'axes.spines.right':False, 'axes.axisbelow':True,
                     'axes.unicode_minus':True, 'axes.titlepad':6})


def save(fig,file):
    fig.savefig(FOLDER/file,format='pdf',metadata={'CreationDate': None,'ModDate': None})
    plt.close(fig)


def curves():
    table=list(records(PAPER/'cumulative_hits.csv'))
    y=np.asarray([[100*float(r['cumulative_rate']) for r in table if r['method']==v and int(r['step'])>=0] for v in METHODS])
    x=np.arange(0,501,25)
    fig,axes=plt.subplots(ncols=2,figsize=(7.02,2.35))
    fig.subplots_adjust(top=.76,bottom=.22,left=.064,right=.973,wspace=.23)
    lines=[]
    for j,ax in enumerate(axes):
        ax.set_xlim(0,500)
        ax.set_xticks(range(0,501,100))
        ax.set_xlabel('优化步数',labelpad=2,fontsize=9)
        ax.grid(axis='y',color=GRID,linewidth=.58)
        ax.tick_params(length=2.5,width=.6,pad=2)
        ax.set_title(['(a)  累计完整命中率（%）','(b)  相对 PGD 的差值（百分点）'][j],fontsize=9.5,loc='left')
        if not j:
            ax.set_ylim(0,66)
            ax.set_yticks([0,20,40,60])
        else:
            ax.set_ylim(-5,1)
            ax.set_yticks([-5,-4,-3,-2,-1,0,1])
            ax.axhline(0,color=INK,lw=.9,ls='--')
        for i in range(j,4):
            val=y[i] if j==0 else y[i]-y[0]
            line,=ax.plot(x,val,color=COLORS[i],linewidth=1.45,marker=['o','s','^','D'][i],
                         ms=3,markevery=(i,4),ls=['-','--','-.','-'][i],label=LABELS[i])
            if not j:
                lines.append(line)
    fig.legend(handles=lines,frameon=False,ncol=4,loc='upper center',bbox_to_anchor=(.5,1.02),
               fontsize=8.6,handletextpad=.45,columnspacing=1.8)
    save(fig,'progress.pdf')


def matrix():
    cells={(r['source'],r['receiver']):float(r['delta_wer_pp']) for r in records(PAPER/'receiver_matrix.csv') if r['method']==METHODS[0]}
    z=np.asarray([[cells.get((s,t),np.nan) for t in RECEIVERS] for s in SOURCES])
    fig,ax=plt.subplots(figsize=(7.08,3.62))
    fig.subplots_adjust(top=.95,bottom=.17,left=.086,right=.902)
    scale=LinearSegmentedColormap.from_list('wer',['#f3f7f9','#bee0df','#62b6af','#187d86','#10355c'])
    scale.set_bad('#e9ebee')
    im=ax.imshow(z,cmap=scale,vmin=0,vmax=50,aspect='auto',interpolation='nearest')
    ax.set_xticks(range(len(RECEIVERS)),RECEIVERS)
    ax.set_yticks(range(len(SOURCES)),SOURCES)
    ax.set_xlabel('接收系统',fontsize=9,labelpad=4)
    ax.set_ylabel('源系统',fontsize=9,labelpad=4)
    ax.set_xticks(np.arange(-.5,len(RECEIVERS),1),minor=True)
    ax.set_yticks(np.arange(-.5,len(SOURCES),1),minor=True)
    ax.grid(which='minor',color='white',lw=.85)
    ax.tick_params(which='both',length=0,pad=4)
    for s in ax.spines.values():
        s.set_visible(False)
    for i,j in np.ndindex(z.shape):
        c=z[i,j]
        ax.text(j,i,'—' if np.isnan(c) else f'{c:.1f}',ha='center',va='center',
                color='white' if c>30 else ('#9ca8ad' if np.isnan(c) else '#0d3547'),fontsize=7.35)
    bar=fig.colorbar(im,cax=fig.add_axes([.923,.17,.014,.78]),ticks=[0,10,20,30,40,50])
    bar.outline.set_visible(False)
    bar.ax.tick_params(length=2,pad=3)
    save(fig,'transfer.pdf')


def example():
    e=np.genfromtxt(PAPER/'example_envelope.csv',delimiter=',',skip_header=1)
    fig,axs=plt.subplots(nrows=3,sharex=True,figsize=(7.05,2.33))
    fig.subplots_adjust(left=.167,right=.986,top=.974,bottom=.17,hspace=.15)
    for j,ax in enumerate(axs):
        amp=.57 if j<2 else .011
        mag=.5 if j<2 else .01
        ax.set_ylim(-amp,amp)
        ax.set_yticks([-mag,0,mag])
        ax.tick_params(length=0,pad=3,labelsize=8)
        ax.set_xlim(0,2.88)
        ax.set_xticks(np.arange(0,2.81,.4))
        ax.grid(axis='x',color=GRID,lw=.55)
        ax.axhline(0,color=SLATE,lw=.45)
        color=[COLORS[0],COLORS[3],COLORS[1]][j]
        ax.fill_between(e[:,0],e[:,1+j*2],e[:,2+j*2],color=color,lw=.35)
        ax.text(-.197,.5,['原始语音','保存波形','波形残差'][j],va='center',transform=ax.transAxes,fontsize=9.1,color=color)
        for sp in ax.spines.values():
            sp.set_visible(False)
    axs[-1].set_xlabel('时间（秒）',fontsize=8.8,labelpad=1.2)
    save(fig,'waveforms.pdf')


if __name__=='__main__':
    curves()
    matrix()
    example()
