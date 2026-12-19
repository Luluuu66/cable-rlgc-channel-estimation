"""Two pre-specified feature fusion models using the phase 09 solver."""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from src.utils import paths
from src.training import mixed as ex
from src.features.fusion import fusion

OUT = paths.result("05_feature_fusion")

if __name__ == "__main__":
    dataset = ex.data()
    for level in ["mix"] + list(map(str, ex.S)):
        ex.main(level, feature_builder=fusion, out=OUT, check_previous=False, dataset=dataset)
