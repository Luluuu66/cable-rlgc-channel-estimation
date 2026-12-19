"""Write the validation progress and final research report from recorded scores."""
from common import *
import datetime
from scripts import report_pages as pages
def replication():
    primary={r['method']:float(r['rmse']) for r in read('blind')}
    extra={r['method']:float(r['rmse']) for r in read('replica/blind')}
    selected=json.loads((OUT/'lock.json').read_text())['selected']
    keys=list(dict.fromkeys([selected['common_no_vmd'],selected['full_no_vmd'],'FLOOR128','LS128_A',
          'RF_E','LGB_E','XGB_E','LS_A','LS_G','LS_E','LS_P','LS_H_db','LS_D']))
    return [(k,f'{primary[k]:.6f}',f'{extra[k]:.6f}') for k in keys]
def read(key):
    with (OUT/(key+'.csv')).open(encoding='utf8') as fp:return list(csv.DictReader(fp))
def interpretation():
    """Descriptive checks added after scoring. Use stored family losses only."""
    main,extra=({r['method']:[float(r[str(s)]) for s in SNR] for r in read(prefix+'blind_snr')}
                for prefix in ('','replica/'))
    for prefix,values in (('',main),('replica/',extra)):
        with np.load(OUT/(prefix+'blind_loss.npz')) as losses:
            for k in ('LS_E','LS_G','LS_P'):
                np.testing.assert_allclose(np.sqrt(losses[k].mean(1)),values[k],rtol=1e-10)
    scores={r['method']:float(r['rmse']) for r in read('blind')}
    g=next(r for r in read('secondary') if r['method']=='LS_G')
    pct=100*(scores['FLOOR128']/scores['LS128_E'])**2
    rows=[[str(s)]+[f'{values[k][i]:.5f}' for values in (main,extra) for k in ('LS_G','LS_E')]
          for i,s in enumerate(SNR)]
    notes=[
        '比較模型時，四個模型都接收相同的複數通道與四頻帶統計 E，並以訓練集的同一組 128 維基底還原阻抗。兩批都是 LS-SVM 誤差最低。原盲測對三種樹模型的校正差值區間均高於零。XGBoost 與 LightGBM 的探索性差值區間涵蓋零，難以區分。',
        f'原盲測 LS128_E 的均方誤差有 {pct:.2f}% 來自 128 維基底無法表示的成分。全頻結果只比較 LS-SVM 的不同輸入，不能用來估計它對全頻樹模型的優勢。',
        '選用特徵時，保留原始複數通道。G 再加上 928 個頻點的幅值（dB）平均與標準差，共兩個值。E 將相同統計分四個連續頻帶計算，共八個值。P 只打亂計算統計量時的頻點分組，保留原始通道順序。',
        f'七級 SNR 等權時，G 比 E 的原盲測 RMSE 低 {-float(g["difference"]):.5f} Ω（{100*(1-scores["LS_G"]/scores["LS_E"]):.2f}%）。按家族配對的改善量 95% 區間為 {-float(g["upper"]):.5f} 至 {-float(g["lower"]):.5f} Ω，屬未校正的探索比較。兩批的 P 也都低於 E，尚無證據顯示必須採用連續四頻帶。',
        '逐級比較屬評分後的探索分析。兩批中 G 最大的改善都出現在 0 dB，15–30 dB 則由 E 略勝。若實際使用集中於高訊噪比，應先訂定權重，另用新資料驗證。此次保留原預選。',
    ]
    return notes,['SNR（dB）','原盲測 G（Ω）','原盲測 E（Ω）','核對批 G（Ω）','核對批 E（Ω）'],rows
def update(partial):
    stats={}
    for p in sorted(OUT.glob('val_*.npy')):
        k=p.stem[4:]
        z=np.load(p)
        if k.startswith("LS_"):
            stats[k]=rmse(z)
            if k[3:] in CORE:stats[k.replace("LS_","LS128_")]=rmse(project(z))
        else:stats[k]=rmse(decode(z))
    stats['FLOOR128']=rmse(project(vtruth))
    stats['MEAN']=rmse(y.mean(0))
    title='3,600 筆電纜 | 模型與特徵比較'
    lines=['# '+title,'','目的為在相同的原始觀測、家族切分與訓練預算規則下，分開估計輸入特徵、回歸模型與輸出壓縮的影響。','',
    '[執行前規格與偏離紀錄](fair3600_plan.md) · [計算程式](../../experiments/14_fair_comparison/) · [結果目錄](../../results/14_fair_comparison/)',
    '','本機更新時間 '+datetime.datetime.now().isoformat(timespec='seconds'),'']
    lines+=['**VMD 收斂限制**　開發資料有 4 列、盲測有 3 列達 2,000 次上限未收斂。延長及重啟也未完全解決。D、B、C、F 統一使用原始上限的末次輸出，只供探索，重跑特徵未用於評分。參見 [處理紀錄](../../results/14_fair_comparison/vmd_recovery.csv)。','']
    if partial:
        lines+=['**開發中。以下僅為已完成組合的驗證結果，空格表示待完成。未做最後排名。**','']
    else:
        choice=json.loads((OUT/'lock.json').read_text(encoding='utf8'))['selected']
        data={r['method']:r for r in read('blind')}
        for item in read('validation'):
            np.testing.assert_allclose(stats[item['method']],float(item['rmse']),rtol=1e-9)
        blind={k:float(r['rmse']) for k,r in data.items()}
        lines+=['## 依驗證集預選後的獨立模擬評分','',
            '驗證集先選出下列兩種設定，盲測家族不參與選擇。共同輸出組的誤差含表示下限，全輸出 LS-SVM 沒有該壓縮限制。','',
            '|比較規則|預選組合|驗證 Ω|盲測 Ω|盲測相對誤差|家族 P95 Ω|','|---|---|---:|---:|---:|---:|']
        for label,id_ in [('共同 128 維（不含 VMD）','common_no_vmd'),('LS-SVM 全輸出（不含 VMD）','full_no_vmd'),('共同 128 維（含探索組）','common'),('全輸出（含探索組）','full')]:
            name=choice[id_]; r=data[name]
            lines.append(f"|{label}|{name}|{stats[name]:.5f}|{blind[name]:.5f}|{float(r['relative_pct']):.3f}%|{float(r['p95']):.5f}|")
        notes,headers,rows=interpretation()
        lines+=['','## 模型與特徵怎麼選','', '\n\n'.join(notes),'',
                '|'+ '|'.join(headers)+'|','|'+ '---:|'*len(headers),
                *['|'+'|'.join(row)+'|' for row in rows],
                '','[核對批各級 SNR](../../results/14_fair_comparison/replica/blind_snr.csv) · [評分前報告程式快照](../../results/14_fair_comparison/report_at_lock.py.txt)','']
        lines+=['','## 六個預先指定的比較','',
          '差值為對手 RMSE 減去 LS128_E，正值代表 LS128_E 誤差較低。按 150 個盲測家族配對重抽 10,000 次，Bonferroni 校正六項，整體名目信心水準 95%。','',
          '|對手|差值 Ω|同時區間 Ω|LS128_E 改善家族數|判讀|','|---|---:|---:|---:|---|']
        for r in read('primary'):
            lo,hi=map(float,[r['lower'],r['upper']])
            verdict='LS128_E 較低' if lo>0 else ('對手較低' if hi<0 else '方向未定')
            if r['method']=='LS128_D':verdict='探索性，原版未收斂'
            lines.append(f"|{r['method']}|{float(r['difference']):.6f}|{lo:.6f} 至 {hi:.6f}|{r['reference_wins']}/150|{verdict}|")
        lines+=['','## 共同輸出盲測 RMSE（Ω）','',*table(blind),'',
        f"只預測訓練平均為 {blind['MEAN']:.5f} Ω。盲測真值投影至訓練集 128 維基底的理論表示下限為 {blind['FLOOR128']:.5f} Ω，僅用來解釋誤差，不能當作可部署預測器。",'',
        '## 全輸出 LS-SVM 特徵選用','',
        '|特徵|驗證 Ω|盲測 Ω|家族 P95 Ω|','|---|---:|---:|---:|']
        for key in CORE+EXTRA:
            k='LS_'+key
            lines.append(f"|{key}|{stats[k]:.6f}|{blind[k]:.6f}|{float(data[k]['p95']):.6f}|")
        lines+=['','[逐 SNR 結果](../../results/14_fair_comparison/blind_snr.csv) · [家族重抽區間](../../results/14_fair_comparison/uncertainty.csv) · [探索性特徵差異](../../results/14_fair_comparison/secondary.csv) · [選擇紀錄](../../results/14_fair_comparison/lock.json) · [預測雜湊](../../results/14_fair_comparison/sealed.json)','']
        lines+=['## 新種子核對','',
            '原盲測與實驗 13 先導資料的線長無重複，但共用種子而有 105 個負載值重疊。解封前另以不同種子產生 150 家族，確認與先導及原盲測沒有相同線長或負載。兩批預測雜湊均在讀取標籤前保存。第二批只作核對，不據此調參或重選。','',
            '|方法|原盲測 Ω|新種子 Ω|','|---|---:|---:|']+['|'+'|'.join(r)+'|' for r in replication()]
        lines+=['','[核對批全部結果](../../results/14_fair_comparison/replica/blind.csv) · [原盲測樹模型描述性差異](../../results/14_fair_comparison/exploratory_tree_pairs.csv)','']
    lines+=['## 驗證集 RMSE（Ω）','',*table(stats),'',
        f"訓練平均為 {stats['MEAN']:.5f} Ω。128 維訓練基底的驗證表示下限為 {stats['FLOOR128']:.5f} Ω。共同輸出 LS128 使用全頻 LS-SVM 預測在訓練基底的正交投影，等同於先投影目標再用相同的核權重預測。",'']
    if partial:
        lines+=['|全輸出 LS-SVM 特徵|驗證 Ω|','|---|---:|']+[f"|{k}|{stats['LS_'+k]:.6f}|" for k in CORE+EXTRA if 'LS_'+k in stats]+['']
    lines+=['## 128 維子空間內的預測誤差（Ω）','',
      '利用正交性，在平方誤差上扣除不可表示的成分，再開根號。這是對主指標的補充，換算不改變共同輸出的排名。','',
      *table({k:np.sqrt(max(0,v*v-stats["FLOOR128"]**2)) for k,v in stats.items()}),
      '以上是驗證集。','']
    if not partial:
        lines+=['獨立盲測的子空間誤差如下。','',
          *table({k:np.sqrt(max(0,v*v-blind["FLOOR128"]**2)) for k,v in blind.items()}),'']
    lines+=['## 解讀範圍','',
      'A 是原始複數通道，D、E、H_db 分別加上 VMD、分頻統計、幅值 PCA。各模型共用四種選項，參數按舊實驗固定，各格只有一種配置。詳細消融定義見執行前規格。原 45 個測試家族不參與本輪比較。','',
      '驗證集已反覆使用。有無差異只適用於本次參數與健康電纜模擬，未以多個訓練種子或新電纜分布重複。不確定不等於等效，沒有儀器重複性資料以判定工程差異。單一打亂分組也不足以確認連續頻帶的機制。','']
    dest=ROOT/'docs/experiment_log/fair3600.md'
    tmp=dest.with_suffix('.partial')
    tmp.write_text('\n'.join(lines),encoding='utf8')
    tmp.replace(dest)
    render_html(stats, partial)


def render_html(stats, partial):
    def grid(values):
        return pages.table(["模型", *CORE], [
            [m, *(f'{values[m+"_"+k]:.6f}' if m+"_"+k in values else "—" for k in CORE)]
            for m in MODELS])

    if not all(np.isfinite(v) for v in stats.values()):
        raise ValueError("Non-finite validation score")
    intro = ("<strong>驗證進行中</strong>。只列出已有預測的組合。破折號表示尚缺結果，目前無盲測排名。"
             if partial else "以驗證集選定組合，再以獨立的 150 個模擬家族評分。")
    body = """<p>3,600 筆開發資料中，3,420 筆訓練、90 筆驗證，原 90 筆測試不參與本次比較。每筆有七級訊噪比。模型參數沿用事前設定。</p>
    <p><strong>VMD 收斂限制</strong>　開發資料 4 列、盲測資料 3 列達到 2,000 次迭代上限仍未收斂。B、C、D、F 使用末次輸出，只供探索。</p>
    <h2>共同 128 維輸出 · 驗證 RMSE（Ω）</h2>
    <p>A 使用原始通道。D、E、H_db 分別另加 VMD、分頻統計與對數幅值 PCA。LS128 把 LS-SVM 的預測投影到與樹模型相同的輸出空間。</p>"""
    if not partial:
        chosen=json.loads((OUT/'lock.json').read_text())['selected']
        test={r['method']:r for r in read('blind')}
        ordered=['common_no_vmd','full_no_vmd']
        body='<h2>驗證集預選的兩種設定</h2>'+pages.table(
            ['輸出條件','預選模型','驗證 Ω','盲測 Ω','相對誤差','家族 P95 Ω'],
            [(title,k,f'{stats[k]:.5f}',f'{float(test[k]["rmse"]):.5f}',f'{float(test[k]["relative_pct"]):.3f}%',
              f'{float(test[k]["p95"]):.5f}') for title,k in zip(['共用 128 維','全頻 LS-SVM'],[chosen[a] for a in ordered])])+body
    body += grid(stats)
    body += (f'<p>用訓練平均曲線預測的驗證 RMSE 為 {stats["MEAN"]:.6f} Ω。'
             f'將驗證真值投影到 128 維基底的誤差下限為 {stats["FLOOR128"]:.6f} Ω，僅供診斷。</p>')
    body += '<h2>全輸出 LS-SVM · 驗證 RMSE（Ω）</h2>'
    labels = ["原始通道", "加 VMD", "加四帶統計", "加幅值 PCA", "加模態峰峰值", "加中心頻率",
              "只用 VMD", "只用幅值 PCA", "只用實虛部 PCA", "加實虛部 PCA", "統計與幅值 PCA",
              "通道加統計與幅值 PCA", "只用四帶統計", "加全頻均值與標準差", "加打亂頻點統計"]
    body += pages.table(["輸入", "驗證 RMSE"], [
        (k+"　"+label, f'{stats["LS_"+k]:.6f}') for k,label in zip(CORE+EXTRA, labels) if "LS_"+k in stats])
    if not partial:
        blind = {r["method"]:float(r["rmse"]) for r in read("blind")}
        body += '<h2>共同輸出的獨立盲測 RMSE（Ω）</h2>' + grid(blind)
        body += f'<p>盲測的 128 維表示下限為 {blind["FLOOR128"]:.5f} Ω。扣除這項平方誤差再開根號，得到下表的子空間預測誤差。直接預測全頻的結果不受此限制。</p>'
        body += grid({k:np.sqrt(max(0,v*v-blind["FLOOR128"]**2)) for k,v in blind.items()})
        body += '<h2>預先指定的六項盲測比較</h2><p>差值為對手減 LS128_E。正值表示 LS128_E 的誤差較低。以 150 家族配對重抽 10,000 次並校正六項比較。含 D 的比較只供探索。</p>'
        body += pages.table(["對手", "差值（Ω）", "同時 95% 區間（Ω）"], [
            (r["method"], pages.score(r["difference"]), pages.score(r["lower"])+" 至 "+pages.score(r["upper"]))
            for r in read("primary")])
        body += '<h2>全頻 LS-SVM 的 15 組特徵</h2><p>下表保留所有組合。按驗證集預選，不依盲測重新排名。</p>'
        body += pages.table(['輸入','原盲測 Ω','核對批 Ω'],[(k+'　'+label,f'{blind["LS_"+k]:.6f}',f'{v["LS_"+k]:.6f}')
            for v in [{r['method']:float(r['rmse']) for r in read('replica/blind')}] for k,label in zip(CORE+EXTRA,labels)])
        body += '<h2>新種子核對</h2><p>原盲測與實驗 13 的線長沒有重複，但有 105 個相同負載值。解封前用不同種子另生成 150 家族，同一批模型再做預測，保留原來的預選結果。</p>'
        body += pages.table(['模型','原盲測 Ω','核對批 Ω'],replication())
        body += '<p>僅涵蓋固定 RLGC、500–1,000 m、25–100 Ω 純電阻和理想同步。驗證集已重用，沒有實體電纜或外推性能的結論。模型各用一種固定設定，不代表所有調參方式的上限。</p>'
        notes,headers,rows=interpretation()
        body=body.replace('<h2>共同 128 維輸出 · 驗證', '<h2>模型與特徵怎麼選</h2>'+
            ''.join('<p>'+p+'</p>' for p in notes)+pages.table(headers,rows)+
            '<p>每個線長家族含兩個負載。以家族切分，1,710 個家族提供 23,940 列訓練觀測。對 928 個頻點的複數誤差取模平方，再對頻點、負載、七級 SNR 與家族等權平均後開根號。相對誤差以真實阻抗均方根為分母。</p>'+
            '<h2>共同 128 維輸出 · 驗證')
        body += '<p><a href="../../results/14_fair_comparison/secondary.csv">探索性差值區間</a>　<a href="../../results/14_fair_comparison/blind_snr.csv">原盲測各級 SNR</a>　<a href="../../results/14_fair_comparison/replica/blind_snr.csv">核對批各級 SNR</a></p>'
    body += '<p><a href="../../docs/experiment_log/fair3600_plan.md">事前規格</a>　<a href="../../docs/experiment_log/fair3600.md">完整比較紀錄</a></p>'
    pages.write(pages.HTML / "fair3600.html", "14", "3,600 筆模型與特徵比較", intro, body)
def table(values):
    def value(k):return f'{values[k]:.6f}' if k in values else '—'
    return ['|模型|A|D|E|H_db|','|---|---:|---:|---:|---:|']+['|'+m+'|'+'|'.join(value(m+'_'+k) for k in CORE)+'|' for m in MODELS]
if __name__=='__main__':
    update(not (OUT/'uncertainty.csv').exists())
    from scripts.publish import catalogue
    catalogue()

