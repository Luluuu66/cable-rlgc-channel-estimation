# 健康 v2 案例 A 的 VMD 試驗

此試驗以 MATLAB Signal Processing Toolbox 的 `vmd` 分解 LS 通道估計的對數幅值。比較 1,857 點完整導頻網格與 928 點抽取網格，並輸出模態、殘差和特徵。

從專案根目錄開啟 MATLAB。第一個指令先產生 VMD 需要的 `results_layered_v2/example_A.mat`，也會更新該資料夾內的其他模擬輸出。

```matlab
addpath(fullfile(pwd, 'research', '03_ofdm_estimation'));
run_rlgc_ofdm_ls("", false, "layered_v2");
run(fullfile(pwd, 'research', '04_vmd', 'run_case_a_vmd.m'));
```

VMD 的圖、特徵表和 MAT 檔會寫入 `research/04_vmd/results_case_a/`。
