"""Plot both the full curve and its tail. Uncertainty is conditional on training draws."""
import csv
from pathlib import Path
import numpy as np
from scipy.io import loadmat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2]
out = root/"results/12_learning_curve/extended2400"
prev = np.load(out.parent/"extended/loss.npz")
d = np.load(out/"loss.npz")
n, loss = d["sizes"],d["mse"]
f = d["validation"]
np.testing.assert_array_equal(f,prev["validation"])
labels = loadmat(root/"datasets/healthy/v2_2400_32sym/labels.mat",squeeze_me=True)
rms = np.sqrt(np.mean(abs(labels["Z_in"][:,np.isin(labels["family_id"],f)])**2))
m = loss.mean(2)
s = np.sqrt(m.mean(-1))
avg = s.mean(0)
gain = -np.diff(s,axis=1)
rng = np.random.default_rng(3314)
counts = rng.multinomial(len(f),np.ones(len(f))/len(f),10000)
boot = np.sqrt(counts@m.reshape(-1,len(f)).T/len(f)).reshape(-1,*s.shape).mean(1)
ci = np.quantile(-np.diff(boot,axis=1),[.025,.975],axis=0)
def write(name,header,rows):
    with (out/name).open("w",encoding="utf8",newline="") as fp:
        w = csv.writer(fp)
        w.writerow(header)
        w.writerows(rows)
write("summary.csv",["families","train_samples","rmse","sd","relative_pct","gain","gain_pct","improved_paths","low","high"],
      ([x,2*x,avg[i],s[:,i].std(ddof=1) if i not in (0,len(n)-1) else "",100*avg[i]/rms,
        *([avg[i-1]-avg[i],100*(1-avg[i]/avg[i-1]),sum(gain[:,i-1]>0),*ci[:,i-1]] if i else [""]*5)] for i,x in enumerate(n)))
write("runs.csv",["seed",*n],([20261218+i,*row] for i,row in enumerate(s)))
by_snr = np.sqrt(loss.mean(-1)).mean(0).T
write("snr.csv",["snr_db",*n],([db,*row] for db,row in zip(d["snr"],by_snr)))
a,b = np.sqrt(m[0,[0,-1]])
write("families.csv",["family","rmse_510","rmse_1110","gain"],zip(f,a,b,a-b))
print((out/"summary.csv").read_text())
print("overall",avg[0]-avg[-1],100*(1-avg[-1]/avg[0]),np.quantile(boot[:,0]-boot[:,-1],[.025,.975]))
print("improved",sum(a>b),"medians",np.median(a),np.median(b),"last gains",gain[:,-1])
print("snr",by_snr)
print("first vs last gain",np.quantile(boot[:,0]-boot[:,1]-boot[:,-2]+boot[:,-1],[.025,.975]))
plt.rcParams.update({"font.family":"Microsoft JhengHei","axes.spines.top":False,"axes.spines.right":False,
    "axes.spines.left":False,"axes.edgecolor":"#ccd5da","text.color":"#17334b",
    "xtick.color":"#365568","ytick.color":"#365568","axes.labelcolor":"#365568"})
fig,(ax,bx) = plt.subplots(1,2,figsize=(11,4.7))
fig.subplots_adjust(left=.065,right=.965,top=.76,bottom=.16,wspace=.23)
fig.text(.055,.9,"健康電纜阻抗反演   /   LS-SVM 驗證學習曲線",fontsize=17,weight="bold")
fig.text(.055,.83,"固定 45 個驗證家族    •    左圖為歷次平均    •    右圖細線為本次 5 種抽樣順序，粗線為平均",fontsize=10)
prev_avg = np.sqrt(prev["mse"].mean((2,3))).mean(0)
ax.plot(prev["sizes"],prev_avg,"o-",color="#5079a1",ms=4)
ax.plot(n,avg,"o-",color="#00756c",ms=5)
ax.set(xticks=[30,210,510,810,1110],ylabel="驗證 RMSE（Ω）",ylim=(0,6))
bx.plot(n,s.T,color="#90bbc7",alpha=.65,lw=1)
bx.plot(n,avg,"o-",color="#00756c",lw=2.5)
bx.set(xticks=n,ylabel="驗證 RMSE（Ω）")
bx.margins(y=.2,x=.1)
for x,val in zip(n,avg):
    bx.annotate(f"{val:.4f}",(x,val),xytext=(0,12),textcoords="offset points",ha="center",weight="bold",
                bbox=dict(boxstyle="round,pad=.12",facecolor="white",alpha=.85,edgecolor="none"))
for axis in (ax,bx):
    axis.grid(axis="y",color="#e5ebef")
    axis.set_xlabel("訓練家族數（每家族兩筆負載）")
fig.savefig(out/"curve.png",dpi=140)

