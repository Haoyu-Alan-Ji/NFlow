"""Draw the comparison figures from the local per-seed tables produced by tables.py."""
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager
from matplotlib.colors import LinearSegmentedColormap, Normalize
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[3]
OUT = ROOT/"figures/bnn/poly_transfer"
SRC = ROOT/"results/bnn/poly_transfer"
FAMILIES = ("Microsoft YaHei","Noto Sans CJK SC","Source Han Sans SC","PingFang SC","SimHei")
font = next((n for n in FAMILIES if n in {f.name for f in font_manager.fontManager.ttflist}),None)
if font:
    plt.rcParams.update({"font.family":font,"axes.unicode_minus":False})
INK, MID, JADE, RED, BLUE = "#172D41","#4E6679","#006B60","#B23D1D","#35549C"
LABELS = ["线性","平方","加性正弦","乘积","正弦交互","混合"]
SHAPES = ["linear","square","sine","product","sin_product","mixed"]
INDEX = [(s,n) for n in (100,2000) for s in SHAPES]
METHODS = ["P1","P2","P3","N0","N2","N6"]


def finish(fig,name):
    OUT.mkdir(exist_ok=True,parents=True)
    fig.savefig(OUT/(name+".png"),dpi=180,bbox_inches="tight",pad_inches=.23,facecolor="white")
    plt.close(fig)


def matrix(ax, cells, labels, title, scale=1, target=False, absolute=False):
    nr,nc=cells.shape
    colors = LinearSegmentedColormap.from_list("gain",[RED,"#F6F8FA",JADE])
    norm = Normalize(-scale,scale,clip=True)
    ax.set_title(title,loc="left",fontsize=12,color=INK,pad=12,fontweight="bold")
    ax.set_xlim(0,nc)
    ax.set_ylim(nr,0)
    ax.set_xticks(np.arange(nc)+.5,labels,fontsize=10)
    ax.xaxis.tick_top()
    ax.tick_params(length=0,pad=5,labelcolor=INK)
    ax.set_yticks([])
    for border in ax.spines.values():
        border.set_visible(False)
    for (r,col),v in np.ndenumerate(cells):
        face=colors(norm(v)) if np.isfinite(v) else "#EBEFF3"
        box=plt.Rectangle((col+.015,r+.02),.97,.96,color=face,lw=0)
        ax.add_patch(box)
        val = f"{v:.2f}" if abs(v)>=.005 else "0.00"
        if absolute:
            val = f"{100*v:.0f}%"
        ax.text(col+.5,r+.5,val if np.isfinite(v) else "—",ha="center",va="center",
                color="white" if abs(v)/scale>.64 else INK,fontsize=9.0)
    if nr==12:
        ax.axhline(6,color="white",lw=4)
        ax.axhline(6,color=MID,lw=.8)
    if nc==6:
        ax.axvline(3,color="white",lw=3)


def first(f,parts):
    fig,axs=plt.subplots(1,3,figsize=(16.6,7.5))
    fig.subplots_adjust(left=.108,right=.99,top=.79,bottom=.15,wspace=.13)
    f = f[f.method.isin(METHODS)].copy()
    by = ["shape","n","method"]
    f["specific"] = np.select([f["shape"]==s for s in SHAPES[:-1]],
        [f["g1_main"],f["g2_main"],f["g_ge3_main"],f["g2_pair"],
         f["g4_pair"]+f["g6_pair"]],default=np.nan)
    hard = parts[(parts["shape"]=="mixed")&(parts.component==8)&parts.d.isin([4,6])]
    agg=hard.groupby(by+["seed"]).gain.sum()*8
    scored=f.set_index(by+["seed"])
    scored["specific"]=scored.specific.fillna(agg)
    scored["exact"]=scored.exact.replace({"False":0,"True":1}).astype(float)
    g=scored.groupby(level=by)
    for j, (series,title) in enumerate(((g.population_r2.median(),"总体信号 R²　中位数"),
                 (g.specific.median(),"目标阶净贡献　中位数"),(g.exact.mean(),"恰好选中十个输入　比例"))):
        cells=series.unstack().reindex(index=INDEX,columns=METHODS).to_numpy()
        matrix(axs[j],cells,METHODS,title,absolute=j==2)
    axs[0].set_yticks(np.arange(12)+.5,[f"{n:,}    {LABELS[SHAPES.index(s)]}" for s,n in INDEX],
                      fontsize=10)
    fig.text(.015,.947,"直接估计与撤掉教师后的网络",color=INK,fontsize=20,fontweight="bold")
    fig.text(.015,.891,"每行 10 个新数据种子    |    P1 岭回归    P2 传统 MFVB    P3 标量 DSS-LVR    |    N0 普通 M50    N2 用 P2 初始化    N6 用 P3 初始化    |    均无 CP",fontsize=11,color=MID)
    fig.text(.015,.071,"目标阶依次为一阶、二阶主效应、三至十阶主效应、二阶交互、真配对四加六阶。混合只取第八分量的四加六阶，按该分量方差归一。",fontsize=10,color=MID)
    fig.text(.015,.026,"其余目标阶以总体信号方差 2.25 为分母。绿色表示正值，红色表示负值，颜色在 ±1 处截断。Ridge 没有纳入概率。0.00 表示四舍五入后为零。",fontsize=10,color=MID)
    finish(fig,"primary")


def mixed(parts):
    block=parts[(parts["shape"]=="mixed")&(parts.d==0)&(parts.method.isin(METHODS))]
    fig,axs=plt.subplots(1,2,figsize=(12.5,5.9))
    fig.subplots_adjust(left=.13,top=.74,bottom=.15,wspace=.16)
    for ax,n in zip(axs,(100,2000)):
        vals=block[block.n==n].groupby(["component","method"]).gain.median().unstack()[METHODS]*8
        matrix(ax,vals.to_numpy(),METHODS,f"训练样本量 {n:,}")
    axs[0].set_yticks(np.arange(8)+.5,["线性 1","线性 2","平方 3","平方 4","正弦 5","正弦 6","乘积 7","正弦交互 8"],fontsize=10)
    fig.text(.015,.92,"混合函数中，八个真实分量各保留了多少",color=INK,fontsize=18,fontweight="bold")
    fig.text(.015,.845,"每个分量各占信号方差的 1/8。按各自方差归一后，表中 1.00 对应恢复该分量的全部信号。",color=MID,fontsize=10)
    fig.text(.015,.045,"10 个种子的净贡献中位数。只累计该分量对应的十阶内主效应或真配对项，截距和其他误差另计。",fontsize=10,color=MID)
    finish(fig,"mixed")


def cp(points,summary):
    contrasts=["N5-N3","N9-N7","N4-N1","N8-N1"]
    fig,axs=plt.subplots(1,4,figsize=(15.7,7.6),sharey=True)
    fig.subplots_adjust(left=.11,top=.79,bottom=.15,right=.99,wspace=.14)
    values=points[points.contrast.isin(contrasts)]
    limit=max(.1,np.ceil(10*values.delta_population_r2.abs().max())/10)
    for j,(ax,contrast) in enumerate(zip(axs,contrasts)):
        color=JADE if j%2==0 else BLUE
        ax.axvline(0,color=MID,lw=.8)
        for i,(shape,n) in enumerate(INDEX):
            r=values[(values["shape"]==shape)&(values.n==n)&(values.contrast==contrast)].sort_values("seed")
            d=summary[(summary["shape"]==shape)&(summary.n==n)&(summary.contrast==contrast)].iloc[0]
            ax.axhspan(i-.49,i+.49,color="#F1F5F8" if i%2==0 else "white",zorder=-1)
            ax.scatter(r.delta_population_r2,i+np.linspace(-.25,.25,len(r)),c=color,s=14,alpha=.5)
            ax.plot([d.population_r2_lo,d.population_r2_hi],[i,i],lw=2,c=INK)
            ax.scatter(d.population_r2_mean,i,marker="D",color=INK,s=24)
        ax.set(xlim=(-limit,limit),ylim=(11.6,-.6))
        ax.axhline(5.5,color=MID,lw=.9)
        ax.set_title(("已初始化  " if j<2 else "普通起点  ")+contrast,fontsize=12,color=color,pad=10)
        ax.tick_params(length=0,pad=7,labelcolor=MID)
        ax.spines[:].set_visible(False)
    axs[0].set_yticks(np.arange(12),[f"{n:,}    {LABELS[SHAPES.index(s)]}" for s,n in INDEX])
    fig.text(.015,.93,"相同起点下，多项式引导比普通 CP 多恢复多少",fontsize=18,color=INK,fontweight="bold")
    fig.text(.015,.865,"末轮总体 R² 配对差。每个彩点对应一个新数据种子，黑菱形为均值，线段为按种子重采样的 95% 均值区间。",fontsize=11,color=MID)
    fig.text(.015,.045,"正数表示引导带来改善。绿色使用 P2，蓝色使用 P3。多项式引导在第 40 步撤掉，第 120 步起所有网络都使用自然训练。",fontsize=10,color=MID)
    finish(fig,"guidance")


if __name__=="__main__":
    def formal(file):
        df = pd.read_csv(SRC/(file+".csv"),low_memory=False)
        return df[df.study=="formal"]
    parts=formal("components")
    first(formal("fits"),parts)
    mixed(parts)
    cp(formal("pairs"),formal("paired_summary"))
