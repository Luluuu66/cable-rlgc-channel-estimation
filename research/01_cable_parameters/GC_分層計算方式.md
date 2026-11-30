# 並聯導納與 G、C：分層介質計算方式

日期：2026-11-13。狀態：已實作 `solve_admittance.m` 與 `run_admittance_calculation.m`，在 MATLAB R2026a 完成 1857 點計算與檢查；已接入理想循環 OFDM／LS，見 `../03_ofdm_estimation/LAYERED_VALIDATION.md`。

## 計算目標與假設

計算每單位長度並聯導納 y(f)=G(f)+jωC(f)，單位 S/m。採用與串聯阻抗相同的理想化同心五層截面、準 TEM 模型，以及 e^(jωt) 相量約定。材料在各層內均勻、線性。

芯線與金屬屏蔽作為徑向電場的兩個電極；兩者之間依序為內半導電層、XLPE、外半導電層。三層承擔同一徑向電流、各層電壓相加，因此以各層徑向阻抗串聯計算。金屬的縱向損耗已由串聯阻抗模型處理，此處不重複加入。

## 沿用的尺寸與材料

參數與 `impedance_config.m` 一致，SI 計算時半徑使用 m。

| 區域 | 內半徑 | 外半徑 | 導電率 σ | 相對介電常數 |
|---|---|---|---|---|
| 內半導電層 | r1=4.6736 mm | r2=4.8260 mm | 100 S/m | 1000 |
| XLPE | r2=4.8260 mm | r3=10.4140 mm | 不另加導電損耗 | 2.26−j0.001 |
| 外半導電層 | r3=10.4140 mm | r4=11.0490 mm | 100 S/m | 1000 |

頻率沿用現有 RLGC／OFDM／LS 的有效正頻率：

\[
f_n=10^6+15625n\ \mathrm{Hz},\qquad n=0,\ldots,1856.
\]

共 1857 點，包含 1 MHz 與 30 MHz；ω=2πf，ε0 沿用設定檔。所有材料層採 μ=μ0；本節的準靜電導納公式不直接使用 μ。

這些是文獻材料值搭配 Config 607 參考尺寸的理想化模型，尚未經特定實物電纜量測校準。

## 每層導納與三層合併

定義每層複數材料係數：

\[
\kappa_i(f)=\sigma_i(f)+j\omega\varepsilon_0\varepsilon_{r,i}^{*}(f).
\]

該層每單位長度徑向導納為：

\[
y_i(f)=\frac{2\pi\kappa_i(f)}{\ln(r_{i,\mathrm{外}}/r_{i,\mathrm{內}})}
\quad[\mathrm{S/m}].
\]

令 p_i=1/y_i，單位 Ω·m，則：

\[
\boxed{
y(f)=\left[
\frac{\ln(r_2/r_1)}{2\pi\kappa_{\mathrm{內半導電}}}
+\frac{\ln(r_3/r_2)}{2\pi\kappa_{\mathrm{XLPE}}}
+\frac{\ln(r_4/r_3)}{2\pi\kappa_{\mathrm{外半導電}}}
\right]^{-1}
}
\]

p_i 是用於分層合併的徑向量，與縱向串聯阻抗 z（Ω/m）不同。對長度 ℓ 的均勻電纜，各層實際徑向阻抗為 p_i/ℓ；總並聯導納則為 yℓ。

取出等效 G、C：

\[
\boxed{G(f)=\operatorname{Re}y(f)\quad[\mathrm{S/m}]}
\qquad
\boxed{C(f)=\frac{\operatorname{Im}y(f)}{\omega}\quad[\mathrm{F/m}]}.
\]

## 介電損耗避免重複計入

在 e^(jωt) 約定下，採用 εr*=εr′−jεr″。因此：

\[
j\omega\varepsilon_0\varepsilon_r^*
=\omega\varepsilon_0\varepsilon_r''+j\omega\varepsilon_0\varepsilon_r'.
\]

本設定的 XLPE 使用 κXLPE=jωε0(2.26−j0.001)，其實部已包含指定的介電損耗，不再加上代表同一損耗的 σ 或 loss tangent。半導電層使用 κsemi=100+jωε0×1000。若日後另有獨立的直流導電率資料，必須先確認與複介電常數中損耗的分工，再加入。

不可直接把三層 y_i 相加，也不可使用已包含半導電層效應的複合絕緣等效介電常數，再另外串入兩個半導電層。

## 後續實作檢查

- 單層退化：只保留均勻介質時，應回到 y=2πκ/ln(b/a)。
- 理想半導電層極限：令兩層 σ 趨近無限大，應回到 XLPE 區域 r2–r3 的單層導納。
- 被動性與單位：本組被動材料應得到 G≥0、C>0，並記錄有限值檢查。
- 與串聯阻抗使用相同且順序一致的頻率點，得到 R、L、G、C 後再建立傳輸線通道。

上述極限、被動性與頻率一致性檢查已通過，另以分層電壓和重建驗證串聯合併。結果與誤差見 `results/admittance_summary.json`。G 約為 4.5463×10^-7 至 1.3772×10^-5 S/m，C 約為 163.47 pF/m。已輸出 G、C 與完整 RLGC 表，已接入理想循環 OFDM／LS；這些數值屬於參考模型計算結果。

## 依據

- 尺寸與材料沿用 `impedance_config.m` 及 `../../docs/串聯阻抗雙方法比較_設定.md` 中的 E_ref-L v1。
- 分層公式由圓柱徑向電流關係 I=2πrℓκE_r、各層電壓積分，以及串聯電壓相加推得。
