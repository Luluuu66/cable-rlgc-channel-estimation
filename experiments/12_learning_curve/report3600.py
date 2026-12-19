"""Chronological validation curve and paired uncertainty."""
from pathlib import Path
import csv
import numpy as np
from scipy.io import loadmat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2]
out = root/"results/12_learning_curve/extended3600"
past = np.load(out.parent/"extended3000/stage_3000.npz")
sizes = np.array([3000,3300,3600])
stages = [np.load(out/f"stage_{n}.npz") for n in sizes[1:]]
fam = past["validation"]
for s in stages:
    np.testing.assert_array_equal(s["validation"],fam)
    np.testing.assert_array_equal(s["snr"],past["snr"])
np.testing.assert_array_equal(stages[0]["train"][:-300],past["train"])
np.testing.assert_array_equal(stages[1]["train"][:-300],stages[0]["train"])
loss = np.stack([past["mse"],*(s["mse"] for s in stages)])
labels = loadmat(root/"datasets/healthy/v2_3600_32sym/labels.mat",squeeze_me=True)
rms = np.sqrt(np.mean(abs(labels["Z_in"][:,np.isin(labels["family_id"],fam)])**2))
def write(name,header,rows):
    with (out/name).open("w",encoding="utf8",newline="") as fp:
        w = csv.writer(fp)
        w.writerow(header)
        w.writerows(rows)
m = loss.mean(1)
scores = np.sqrt(m.mean(-1))
counts = np.random.default_rng(3314).multinomial(len(fam),np.ones(len(fam))/len(fam),10000)
boot = np.sqrt(counts @ m.T / len(fam))
def interval(x):
    return np.quantile(x,[.025,.975])
steps = [(0,1),(1,2),(0,2)]
write("summary.csv",["total","families_train","samples_train","rmse","relative_pct"],
    ([n,(n-180)//2,n-180,s,100*s/rms] for n,s in zip(sizes,scores)))
write("gains.csv",["from","to","gain","gain_pct","lower","upper","families_improved"],
    ([sizes[i],sizes[j],scores[i]-scores[j],100*(1-scores[j]/scores[i]),*interval(boot[:,i]-boot[:,j]),sum(m[i]>m[j])] for i,j in steps))
write("families.csv",["family",*sizes],([g,*r] for g,r in zip(fam,np.sqrt(m.T))))
write("snr.csv",["snr_db",*sizes],([s,*r] for s,r in zip(past["snr"],np.sqrt(loss.mean(-1)).T)))
for f in ("summary.csv","gains.csv","snr.csv"):
    print((out/f).read_text())
print("Difference between step gains",interval(boot[:,0]-2*boot[:,1]+boot[:,2]))
print("Family medians",np.median(np.sqrt(m),axis=1))

series = [2400,2700,3000,3300,3600]
all_losses = [np.load(out/"stage_2400.npz")["mse"],np.load(out.parent/"extended3000/stage_2700.npz")["mse"],*loss]
all_scores = np.sqrt(np.mean(all_losses,axis=(1,2)))
byfamily = np.sqrt(np.mean(all_losses,axis=1))
focus = [153,88,21]
chosen = np.isin(fam,focus)
print("Three share of SSE gain", (m[0]-m[-1])[chosen].sum()/(m[0]-m[-1]).sum())
print("Other 42",np.sqrt(m[:,~chosen].mean(1)))
print("Family paths")
for g in focus:
    print(g,byfamily[:,fam==g].ravel())
print("Worse",list(zip(fam[m[-1]>m[0]],(np.sqrt(m[-1])-np.sqrt(m[0]))[m[-1]>m[0]])))
print("SNR proportions",loss[-1].sum(1)/loss[-1].sum())
print("All scores",all_scores)
write("trajectory.csv",["family",*series],([g,*r] for g,r in zip(fam,byfamily.T)))
plt.rcParams.update({"font.family":"Microsoft JhengHei","axes.spines.top":False,"axes.spines.right":False,
    "axes.spines.left":False,"axes.edgecolor":"#ccd5da","text.color":"#17334b",
    "xtick.color":"#365568","ytick.color":"#365568","axes.labelcolor":"#365568"})
fig,(ax,bx) = plt.subplots(1,2,figsize=(11,4.9))
fig.subplots_adjust(left=.08,right=.97,top=.73,bottom=.17,wspace=.26)
fig.text(.055,.9,"健康電纜阻抗反演   /   每批增加 300 筆",fontsize=17,weight="bold")
fig.text(.055,.82,"固定 45 個驗證家族，七種訊噪比混合訓練    •    右圖追蹤 2,400 筆時誤差最高的三個家族",fontsize=10)
ax.plot(series[:3],all_scores[:3],"o-",color="#5079a1",lw=2.4)
ax.plot(series[2:],all_scores[2:],"o-",color="#00756c",lw=2.6)
ax.set(ylabel="整體驗證 RMSE（Ω）",ylim=(0,.32))
for n,v in zip(series,all_scores):
    ax.annotate(f"{v:.4f}",(n,v),xytext=(0,10),textcoords="offset points",ha="center",fontsize=10)
for g,c,s in zip(focus,["#00756c","#c55d26","#5079a1"],["o","s","^"]):
    bx.plot(series,byfamily[:,fam==g].ravel(),marker=s,lw=2,color=c,label=f"家族 {g}")
bx.plot(series,np.median(byfamily,axis=1),"--",color="#8797a3",label="家族中位數")
bx.set(ylabel="各家族 RMSE（Ω）",ylim=(0,1.04))
bx.legend(frameon=False,fontsize=9)
for axis in (ax,bx):
    axis.set(xticks=series,xlim=(2310,3690))
    axis.grid(axis="y",color="#e5ebef")
    axis.set_xlabel("資料總筆數")
fig.savefig(out/"curve.png",dpi=145)

