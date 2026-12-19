"""Build three self-contained Traditional Chinese HTML reports from experiment 15."""
import csv
from pathlib import Path
from html.parser import HTMLParser

root = Path(__file__).resolve().parents[2]
src = root / 'results/15_band_mechanism'
dest = root / 'reports/html'
dest.mkdir(parents=True, exist_ok=True)
def read(name):
    with (src / (name+'.csv')).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

scores = {r['model']: tuple(float(r[k]) for k in ('inside','outside')) for r in read('summary')}
ci = {(r['ref'],r['region']):r for r in read('contrasts') if r['candidate']=='E_50'}
names = ['band-physics','band-weights','length-extrapolation']
titles = ['頻段與電纜物理','特徵權重與分頻效果','線長外推與誤差下限']
css = """
*{box-sizing:border-box}body{margin:0;background:#f6f6f0;color:#172e35;font:17px/1.85 system-ui,"Microsoft JhengHei",sans-serif}
main{width:min(970px,91%);margin:auto;padding:32px 0 60px}nav,header,footer{display:flex;flex-wrap:wrap;gap:12px;align-items:center;justify-content:space-between}
header,small,b,footer{font:600 13px/1.65 Consolas,monospace;letter-spacing:.05em;color:#406067}
nav{justify-content:start;margin:24px 0 48px;gap:6px}a{color:#07655e;text-underline-offset:4px}
nav a{padding:7px 15px;border-radius:32px;font-size:15px;text-decoration:none}nav a:hover,nav a[aria-current]{background:#143b42;color:white}
h1{font-size:clamp(30px,4.7vw,50px);line-height:1.32;letter-spacing:-.03em;margin:12px 0 20px}h2{font-size:24px;line-height:1.5;margin:40px 0 14px}
.intro{max-width:810px;font-size:20px}figure,aside{margin:26px 0;padding:clamp(15px,3vw,30px);background:white;border-radius:20px}
aside{background:#deeee6}strong,b{color:#09695e}figcaption{font-weight:700;margin-bottom:16px}
.row{display:grid;grid-template-columns:1.25fr repeat(2,1fr);gap:18px;align-items:center;padding:10px 0;border-bottom:1px solid #e2e9e5;font-variant-numeric:tabular-nums}
.row span{font-size:16px}.bar{height:8px;background:#edf1ee;border-radius:6px;margin-top:5px}.bar i{display:block;height:100%;border-radius:6px;background:#148476}
.row div:last-child i{background:#c56a37}.row:first-of-type{font-weight:bold}.row:first-of-type div:last-child{color:#a84f22}
small{display:block;letter-spacing:0;margin-top:14px;font-weight:400;font-size:14px}.eq{font:18px/1.9 Cambria,serif;overflow-wrap:anywhere}
details,footer{border-top:1px solid #cdd9d3;margin-top:36px;padding-top:20px}summary{cursor:pointer;font-weight:bold}
table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums}td,th{text-align:left;border-bottom:1px solid #ccd9d4;padding:10px 8px}.scroll{overflow:auto}
@media(max-width:620px){.row{gap:9px}.row span,.row div,table{font-size:14px}nav a{padding:6px 9px}nav{margin-bottom:24px}.intro{font-size:18px}h2{font-size:21px}}
@media print{nav{display:none}body{background:white;font-size:11pt}main{width:100%;padding:0}figure,aside,tr,.row{break-inside:avoid}h2{break-after:avoid}*{print-color-adjust:exact}}
"""

def chart(title,heads,rows,limits,note):
    html = f'<figure><figcaption>{title}</figcaption><div class="row">'+''.join(f'<div>{v}</div>' for v in heads)+'</div>'
    for label,x,y in rows:
        html += f'<div class="row"><span>{label}</span>'
        for value,limit in zip((x,y),limits):
            assert 0 <= value <= limit
            html += f'<div>{value:.4f}<div class="bar" aria-hidden="true"><i style="width:{100*value/limit:.4f}%"></i></div></div>'
        html += '</div>'
    return html+f'<small>{note}</small></figure>'

def rmse(title,items):
    return chart(title,['模型或設定','內區 Ω','外區 Ω'],[(label,*scores[k]) for k,label in items],(5,5),'兩欄刻度皆為 0–5 Ω。合併每區全部樣本與頻點的複數平方誤差後開根，越低越好。')

def intervals(keys):
    html='<div class="scroll"><table><thead><tr><th>比較</th><th>內區差值與 95% 區間</th><th>外區差值與 95% 區間</th></tr></thead><tbody>'
    for k in keys:
        html+=f'<tr><td>{k.split("_")[0]} − E</td>'
        for reg in ['in','out']:
            r=ci[k,reg]
            html+='<td>'+('{:+.4f} [{:+.4f}, {:+.4f}]'.format(*(float(r[j]) for j in ('gain','low','high'))))+'</td>'
        html+='</tr>'
    return html+'</tbody></table></div><small>單位 Ω。正值表示四帶 E 誤差較低。依線長配對同步重抽 10,000 次，取百分位區間，種子 3314。多項比較僅供探索。</small>'

def page(i,question,intro,body,links):
    nav=''.join('<a href="'+n+'.html"'+(' aria-current="page"' if i==j else '')+f'>15.{j+1}　{titles[j]}</a>' for j,n in enumerate(names))
    refs='　'.join(f'<a href="../../{path}">{label}</a>' for label,path in links)
    nxt=(i+1)%3
    html=f'''<!doctype html><html lang="zh-Hant"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>{titles[i]}｜XLPE 電纜研究</title><style>{css}</style><main>
<header><span>▥　XLPE　/　入口阻抗估計</span><span>實驗 15　 ·　 第 {i+1} / 3 篇</span></header>
<nav aria-label="三份研究報告">{nav}</nav><b>研究問題　0{i+1}　/　{titles[i]}</b><h1>{question}</h1>
<p class="intro">{intro}</p>{body}
<h2>資料與適用範圍</h2>
<p>健康 XLPE 電纜模擬，訊源內阻 50 Ω，兩個電阻負載從 25 至 100 Ω 抽樣。OFDM 使用 32 個符號、20 dB 訊雜比及 928 個頻點。訓練與驗證分別用 210、45 個線長，範圍為 500 至 900 m。另取 45 對線長，每對在內區（800 至 900 m）和外區（900 至 1,000 m）共用同一組負載。各區間皆不含右端點。</p>
<p>本系列為探索性模擬，尚未用實體電纜驗證，也未設定工程容許誤差。結果無法直接推論老化程度。</p>
<details><summary>專案內的資料與重算程式</summary><p>{refs}</p><small>報告可離線單獨閱讀。上述來源連結需保留原專案目錄。</small></details>
<footer><span>XLPE　/　研究紀錄　15.{i+1}</span><a href="{names[nxt]}.html">{titles[nxt]} →</a></footer></main></html>'''
    HTMLParser().feed(html)
    for _,path in links:
        assert (root/path).is_file(),path
    (dest/(names[i]+'.html')).write_text(html,encoding='utf-8')

exp='experiments/15_band_mechanism/'
res='results/15_band_mechanism/'
verify=('物理與投影重算',exp+'verify_physics.py')
summary=('評分摘要',res+'summary.csv')
contrast=('配對比較',res+'contrasts.csv')
page(0,'不同頻段能看見哪些電纜特性？','低頻保留較強的負載反射。高頻的往返相位隨線長改變得更快，但反射也衰減得更厲害。這兩種趨勢同時存在。',chart('900 m 電纜的往返傳播',['頻段 MHz','振幅因子 RMS','相位變化率 rad/m'],[
('01　1–8.21875',.38316558,.30707387),('02　8.25–15.46875',.14200058,.78897149),('03　15.5–22.71875',.05995542,1.27054932),('04　22.75–29.96875',.02565686,1.75196176)],(.4,2),'每帶 232 個頻點，間距 31.25 kHz。綠色刻度 0–0.4，橘色刻度 0–2 rad/m。兩欄單位不同，請在同欄比較。')+'''
<aside><strong>如何讀這張圖</strong><br>在相同負載反射係數下，第一帶的往返振幅因子約是第四帶的 15 倍。線長增加 1 m 時，第四帶的平均往返相位變化量約是第一帶的 5.7 倍。相位變化快，仍須有足夠的訊號才能辨識。</aside>
<h2>從電纜參數推到入口阻抗</h2>
<p>每米電阻 R、電感 L、電導 G 和電容 C 隨頻率變化。令 ω = 2πf，傳播常數的實部 α 決定衰減，虛部 β 決定相位。</p>
<figure class="eq">γ = α + jβ = √[(R + jωL)(G + jωC)]<br>Γ<sub>in</sub> = Γ<sub>L</sub> exp(−2αℓ) exp(−j2βℓ)<br>Z<sub>in</sub> = Z<sub>c</sub> (1 + Γ<sub>in</sub>) / (1 − Γ<sub>in</sub>)</figure>
<p>ℓ 是線長，Z<sub>c</sub> 是特性阻抗，Γ<sub>L</sub> 是負載反射係數。訊號往返兩次單程距離，因此指數中有 2。圖中分別計算 exp(−2αℓ) 的帶內均方根與 2β 的帶內平均。選 900 m 是為了對齊訓練邊界。振幅因子未乘上 Γ<sub>L</sub>，不能當作接收端電壓。</p>
<h2>模型實際保留了什麼？</h2>
<p>四帶摘要把估測通道 H 的 20 log₁₀|H| 分成四段，每段取平均值與標準差。平均值描述幅度水準，標準差描述起伏程度。兩條曲線即使峰谷位置不同，也可能得到相同摘要。</p>
<p>原始複數 H 仍含相位。新增的八個統計量無法直接讀出相位斜率，也沒有證據能把四帶各自指定為單一電纜參數的量測通道。下一份報告檢驗保留連續頻帶是否有額外效益。</p>''',[('RLGC 原始表','datasets/reference/01_cable_parameters/results/health_v1_v2/v2_rlgc.csv'),verify,('模擬設計',exp+'generate_mechanism.m')])

page(1,'改善來自頻帶位置，還是特徵權重？','只加入全頻 dB 均值，內區誤差就從 2.898 降到 1.629 Ω，與四帶的 1.648 Ω 相近。結果支持模型更重視整體幅值，尚無法證明固定四帶是必要條件。',rmse('實驗 15　｜　保留原始通道，更換摘要',[
('A','A　原始通道'),('E_50','E　四帶統計'),('M_50','M　全頻均值'),('R_50','R　全頻 RMS 轉 dB'),('G_50','G　全頻均值與標準差'),('C_50','C　去均值後分帶'),('P_50','P　固定打亂頻點'),('U_50','U　逐筆打亂帶標籤'),('X_50','X　隨機八維')])+'''
<h2>三個對照如何區分原因？</h2>
<p><strong>移除整體幅值。</strong> C 只在製作摘要前扣除每筆全頻 dB 均值，原始通道仍保留。內區相對 A 的改善由 1.250 縮至 0.030 Ω。X 加入同樣維數的隨機值也無法重現改善。</p>
<p><strong>打亂頻率鄰接關係。</strong> P 對所有樣本使用同一套頻點置換，再分成四組。內區比 E 低 0.044 Ω，外區僅高 0.006 Ω。連續分帶沒有跨區一致的優勢。</p>
<p><strong>打亂樣本間對應。</strong> U 為每筆樣本重新排列四帶，均值與標準差成對移動。兩區皆變差。這會同時改變標準化與距離，無法單獨歸因於頻率位置。P、U 各合併 20 組種子的平方損失。另依均值排序時，690 筆的順序完全一致，故該對照無法辨識位置效果。</p>'''+intervals(['A','M_50','P_50','U_50'])+'''
<h2>八個欄位為何能改變預測？</h2>
<p>LS-SVM 使用高斯核。原始通道有 928 個複數點，拆成 1,856 欄。四帶摘要只有 8 欄。各欄以訓練集標準化，再對各組的平方距離取平均，分別記為 D<sub>H</sub> 和 D<sub>S</sub>。</p>
<figure class="eq">D = (1 − η) D<sub>H</sub> + η D<sub>S</sub><br>K = exp[−D / (2w²)]</figure>
<p>η 是摘要權重，w 是核寬。預先指定的中點 η = 0.5 讓兩組各占一半。此時單一摘要欄的平方差係數為單一通道欄的 232 倍。這是距離公式的係數，不能解讀為物理重要性。</p>'''+rmse('四帶權重掃描　｜　每個設定各自調參',[('A','0%　只用通道'),('E_25','25%'),('E_50','50%'),('E_75','75%'),('E_100','100%　只用摘要')])+'''
<aside><strong>權重越大，效果未必越好。</strong> 驗證集選出 50%。只用摘要時，內區誤差升至 4.718 Ω。外區五個設定中，原始通道誤差最低。</aside>
<p>各組用同一驗證集挑選核寬與正則化。另固定 E 選出的 w = 1、λ = 10⁻⁸，M 與 P 的結果仍與表中一致至小數第四位。E 的正則化觸及搜尋下界，條件數約 5.19 × 10⁹。M 與 E 的內區差值區間跨零，尚未證明兩者等效。</p>''',[summary,contrast,('選參紀錄',res+'locked.csv'),('消融程式',exp+'study.py')])

page(2,'為什麼超過訓練線長後，改善消失了？','在 45 對線長中，四帶模型在內區有 44 對勝過原始通道，到了外區只剩 15 對。兩批模擬都顯示，外推時模型能組合出的阻抗曲線受到明顯限制。',rmse('實驗 15　｜　同一組負載，跨過 900 m',[('mean','訓練阻抗平均曲線'),('A','A　原始通道'),('E_50','E　原始通道加四帶')])+intervals(['A'])+'''
<p>四帶在內區降低 1.250 Ω，外區反而增加 0.058 Ω。外區改善量減內區改善量為 −1.308 Ω，95% 配對區間為 [−1.624, −1.008] Ω。先導實驗 13 也呈現相同方向，內區從 2.926 降至 1.590 Ω，外區從 4.226 升至 4.301 Ω。</p>
<h2>如果已經知道答案，模型能有多接近？</h2>
<p>這個 LS-SVM 使用同一組實數係數組合訓練阻抗曲線。把每條曲線的實部與虛部串成 1,856 維向量，420 筆訓練資料扣除平均後，兩批都只有 419 個有效方向。</p>
<p>用奇異值分解（SVD）找出這些方向，將每條真實曲線投影到模型能表示的範圍。即使允許直接用真值挑選最佳係數，剩餘的垂直距離仍無法靠改變輸入特徵消除。</p>'''+chart('最佳投影仍留下的誤差',['批次','內區 Ω','外區 Ω'],[('13　先導',.629908,3.784921),('15　新種子',.740153,3.682896)],(4,4),'兩欄刻度皆為 0–4 Ω。這是使用真值計算的樂觀下限，僅適用於此輸出表示。')+'''
<aside><strong>外區約 71% 的四帶均方誤差落在可表示範圍之外。</strong><br>實驗 15 的比例為 (3.683 / 4.378)² ≈ 70.8%。這個比例使用平方誤差。A 和 E 共用同一下限，所以它能解釋外推的困難，無法單獨解釋兩者的排名。</aside>
<h2>線長改變時，還有哪些因素？</h2>
<p>反射相位含有 −2βℓ。線長改變會移動不同頻率的峰谷。整體幅值可以幫助模型在已見範圍找到相似樣本，但不保證能推算新線長的峰谷位置。900 m 是資料設計的分界，沒有物理突變的證據。兩區結果也無法證明誤差會隨距離單調增加。</p>
<p><strong>下一個可檢驗的問題</strong>是改用能描述傳播延遲的輸出表示後，外區誤差能否下降。比較時應固定輸入與訓練樣本，並分開報告額外使用真實線長或 RLGC 的方法。</p>''',[summary,contrast,verify,('先導實驗','experiments/13_length_pilot/run.py')])
for n in names:
    path=dest/(n+'.html')
    assert all(other+'.html' in path.read_text(encoding='utf-8') for other in names)
    print(path, path.stat().st_size)

if __name__ == "__main__":
    import sys
    sys.path.insert(0, str(root))
    from scripts.publish import catalogue
    catalogue()
