"""Package the preselected portable predictor, test H-only replay and smoke example."""
from io import BytesIO
from zipfile import ZipFile, ZIP_DEFLATED
import numpy as np
import design as d
from predict import Predictor

def package():
    out=d.OUT
    weights=out/"hybrid_fit1.npz"
    assert d.sha(weights)=="6cf7c47824111a67f1bdb7fc0014bd5c3e828ff1a3978c34ae058bd4fc36ebcb"
    model=Predictor(weights)
    sample=BytesIO()
    with np.load(out/"replay_RC_10dB.npz") as case:
        assert (int(case["fit"]),str(case["load"]),int(case["snr"]))==(1,"RC",10)
        assert np.min(case["length_m"])>=900 and np.max(case["length_m"])<1000
        with np.load(out/"band3_snr10.npz") as raw:
            assert d.digest(case["M"])==raw["pred_sha"][3,0,3].decode()
            assert d.digest(case["H"])==raw["H_sha"][3].decode()
        z,w=model.predict(case["H"])
        dz=float(abs(z-case["M"]).max())
        dw=float(abs(w-case["w"]).max())
        assert dz<1e-6 and dw<1e-11
        np.savez(sample,H=case["H"][:4],freq_hz=case["freq_hz"])
    guide="""# 通道特徵自適應混合模型

目的為用複數通道估計電纜入口阻抗。此為本次事前選定的第一批模型，完整研究統計涵蓋五批獨立重訓。

解壓縮後在資料夾中使用有 NumPy 的 Python。下列命令會產生新檔 prediction.npz。

~~~shell
python predict.py hybrid_fit1.npz example_channels.npz prediction.npz
~~~

範例為這次測試中 900–1,000 m、串聯 RC、10 dB 的前四筆模擬通道。輸入檔只包含 H 與頻率軸。若換成自己的檔案，H 為樣本數 × 928 的複數矩陣，freq_hz 是可選的 Hz 頻率向量。輸出 M 為同尺寸的複數入口阻抗（Ω），w 為每筆四個相位補償權重，每段 232 點，H² 權重為 1−w。

~~~python
import numpy as np
from predict import Predictor
model = Predictor("hybrid_fit1.npz")
with np.load("example_channels.npz") as data:
    Z, w = model.predict(data["H"])
print(Z.shape, w.shape)
~~~

輸入必須使用負載端電壓與開路訊源電壓之比。每列依 1 MHz 到 29.96875 MHz 排列，間距 31.25 kHz。請保留相位、尺度和參考面。訓練使用固定健康 v2 模擬、50 Ω 訊源、理想同步，基礎專家只見 500–900 m 純電阻、20 dB，權重則另見五種負載和七級 SNR 的校準通道。未做實體或老化驗證。長線及低電阻有退步案例。
"""
    dest=out/"channel_blend_numpy.zip"
    with ZipFile(dest,"w",compression=ZIP_DEFLATED,compresslevel=2) as zf:
        zf.write(weights,weights.name)
        zf.write(d.HERE/"predict.py","predict.py")
        zf.writestr("README.md",guide)
        zf.writestr("example_channels.npz",sample.getvalue())
    with ZipFile(dest) as zf:
        assert zf.testzip() is None
        assert zf.read("predict.py")== (d.HERE/"predict.py").read_bytes()
        local=Predictor(BytesIO(zf.read(weights.name)))
        with np.load(BytesIO(zf.read("example_channels.npz"))) as f:
            y,u=local.predict(f["H"])
        np.testing.assert_allclose(y,z[:4],rtol=0,atol=1e-6)
        np.testing.assert_allclose(u,w[:4],rtol=0,atol=1e-11)
    print(dest,dest.stat().st_size,"Max replay differences",dz,dw)

if __name__=="__main__":
    package()
