"""Summarize saved validation losses and paired differences."""
import csv
import sys
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

out = Path(__file__).resolve().parents[2] / "results/12_learning_curve"
extended = "--extended" in sys.argv
if extended:
    out = out / "extended"
data = np.load(out / "loss.npz")
n, loss = data["sizes"], data["mse"]
m = loss.mean(axis=2)
scores = np.sqrt(m.mean(-1))
avg, sd = scores.mean(0), scores.std(0, ddof=1)
gain = scores[:,:-1] - scores[:,1:]
rng = np.random.default_rng(3314)
# Resample whole validation families jointly across sizes, averaging over fixed paths.
weights = rng.multinomial(m.shape[-1], np.ones(m.shape[-1])/m.shape[-1], 10000)
boot = np.sqrt(weights @ m.reshape(-1,m.shape[-1]).T / m.shape[-1]).reshape(-1,*scores.shape).mean(1)
ci = np.quantile(-np.diff(boot, axis=1), [.025,.975], axis=0)
def save(name, header, rows):
    with (out / name).open("w", newline="", encoding="utf8") as file:
        writer = csv.writer(file)
        writer.writerow(header)
        writer.writerows(rows)
save("runs.csv", ["seed", *n], ([20261218+i,*row] for i,row in enumerate(scores)))
save("summary.csv", ["families","mean_rmse","sd","gain","improved_paths","gain_lower","gain_upper"],
     ([x,avg[i],sd[i] if x not in (210,510) else "",*([gain[:,i-1].mean(),sum(gain[:,i-1]>0),*ci[:,i-1]] if i else [""]*4)] for i,x in enumerate(n)))
if extended:
    diff = boot[:,6]-boot[:,-1]
    print("Reduction",avg[6]-avg[-1],1-avg[-1]/avg[6],np.quantile(diff,[.025,.975]))
    print("Improved families",sum(m[0,6]>m[0,-1]))
    f0,f1 = np.sqrt(m[0,[6,-1]])
    save("families.csv",["family_id","rmse_210","rmse_510","gain"],
         zip(data["validation"],f0,f1,f0-f1))
    print("Median family RMSE",np.median(f0),np.median(f1))
    print("Worse",data["validation"][f0<f1],(f1-f0)[f0<f1])
sn = np.sqrt(loss.mean(-1)).mean(0)
save("snr.csv", ["snr_db",*n], ([s,*row] for s,row in zip(data["snr"],sn.T)))
print((out/"summary.csv").read_text())
print(sn[-2:], "last gains", gain[:,-1])
plt.rcParams.update({"font.family":"Microsoft JhengHei","axes.spines.top":False,"axes.spines.right":False,
                     "axes.spines.left":False,"axes.edgecolor":"#ccd5da","text.color":"#17334b",
                     "xtick.color":"#365568","ytick.color":"#365568","axes.labelcolor":"#365568"})
fig, ax = plt.subplots(figsize=(11 if extended else 9,5))
if extended:
    ax.axvspan(210,525,color="#edf8f5")
    ax.set_xlim(15,525)
    ax.text(350,5.35,"新增 300 個訓練家族",color="#00756c",ha="center")
fig.subplots_adjust(left=.11,right=.95,top=.78,bottom=.16)
fig.text(.075,.90,"電纜阻抗反演  /  驗證集學習曲線",fontsize=17,weight="bold")
fig.text(.075,.835,"LS-SVM    •    45 個固定驗證家族    •    細線為 20 次抽樣，粗線為平均值",fontsize=11)
ax.grid(axis="y",color="#e5ebef")
ax.plot(n,scores.T,color="#83b2c2",alpha=.38,lw=1)
ax.plot(n,avg,"o-",color="#00756c",lw=2.8,ms=7)
for x,y in zip(n,avg):
    ax.annotate(f"{y:.2f}", (x,y),xytext=(0,12),textcoords="offset points",ha="center",weight="bold",
                bbox=dict(boxstyle="round,pad=.17",facecolor="white",alpha=.87,edgecolor="none"))
ax.set(xticks=n,xlabel="訓練電纜家族數（每家族兩筆負載）",ylabel="驗證 RMSE（Ω）")
ax.margins(y=.13)
fig.savefig(out/"curve.png",dpi=165)
