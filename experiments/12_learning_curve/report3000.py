"""Report the chronological curve separately from the five reshuffled midpoints."""
from pathlib import Path
import csv
import numpy as np
from scipy.io import loadmat
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2]
out = root/"results/12_learning_curve/extended3000"
past = np.load(out.parent/"extended2400/loss.npz")
sizes = np.array([2400,2700,3000])
stages = [np.load(out/f"stage_{n}.npz") for n in sizes[1:]]
fam = past["validation"]
for s in stages:
    np.testing.assert_array_equal(s["validation"],fam)
    np.testing.assert_array_equal(s["snr"],past["snr"])
np.testing.assert_array_equal(stages[1]["train"][:-300],stages[0]["train"])
loss = np.stack([past["mse"][0,-1],*(s["mse"] for s in stages)])
labels = loadmat(root/"datasets/healthy/v2_3000_32sym/labels.mat",squeeze_me=True)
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

# Post-hoc influence check only. All headline scores include every family.
worst = np.argsort(m[0])[-3:][::-1]
change = m[0]-m[-1]
print("Top three baseline families",fam[worst],"share of SSE gain",change[worst].sum()/change.sum())
trim = np.sqrt(np.delete(m,worst,axis=1).mean(1))
print("Other families",trim,1-trim[-1]/trim[0])
print("Family concentration",[(int(fam[i]),float(change[i]/change.sum())) for i in worst])
print("Worst family now",fam[m[-1].argmax()],np.sqrt(m[-1].max()))

check = np.load(out/"sensitivity.npz")
middle = np.sqrt(check["mse"].mean((1,2)))
assert len(middle)==5
write("sensitivity.csv",["seed","rmse_2700","first_gain","second_gain"],
    ([seed,v,scores[0]-v,v-scores[-1]] for seed,v in zip(check["seeds"],middle)))
print("Midpoints",middle,"mean and SD",middle.mean(),middle.std(ddof=1))
print("Mean gains",scores[0]-middle.mean(),middle.mean()-scores[-1])
prev = np.sqrt(past["mse"].mean((2,3))).mean(0)
print("Previous",prev)
plt.rcParams.update({"font.family":"Microsoft JhengHei","axes.spines.top":False,"axes.spines.right":False,
    "axes.spines.left":False,"axes.edgecolor":"#ccd5da","text.color":"#17334b",
    "xtick.color":"#365568","ytick.color":"#365568","axes.labelcolor":"#365568"})
fig,(ax,bx)=plt.subplots(1,2,figsize=(11,4.8),gridspec_kw={"width_ratios":[1.6,1]})
fig.subplots_adjust(left=.075,right=.97,top=.73,bottom=.17,wspace=.23)
fig.text(.055,.9,"健康電纜阻抗反演   /   每批增加 300 筆",fontsize=17,weight="bold")
fig.text(.055,.82,"LS-SVM   •   固定 45 個驗證家族   •   每組資料保留 180 筆供驗證與測試",fontsize=10)
px = past["sizes"]*2+180
ax.plot(px,prev,"o-",color="#5079a1",ms=6,label="前期曲線")
ax.plot(sizes,scores,"o-",color="#00756c",ms=7,lw=2.7,label="依生成順序")
ax.set(xticks=np.r_[px,sizes[1:]],ylabel="驗證 RMSE（Ω）",ylim=(0,.65))
ax.legend(frameon=False,fontsize=9)
for x,z in zip(np.r_[px,sizes[1:]],np.r_[prev,scores[1:]]):
    ax.annotate(f"{z:.3f}",(x,z),xytext=(0,11),textcoords="offset points",ha="center",fontsize=9)
for i,value in enumerate(middle):
    bx.plot(sizes,[scores[0],value,scores[-1]],"o-",ms=3,color="#9bbacb",alpha=.85,label="重抽 5 次" if not i else None)
bx.plot(sizes,scores,"o-",color="#00756c",lw=2.6,ms=6,label="依生成順序")
bx.set(xticks=sizes,title="改變新增家族的加入順序")
bx.set_xlim(2350,3050)
bx.margins(y=.15)
bx.legend(frameon=False,fontsize=9)
for a in (ax,bx):
    a.grid(axis="y",color="#e5ebef")
    a.set_xlabel("資料總筆數")
fig.savefig(out/"curve.png",dpi=145)

