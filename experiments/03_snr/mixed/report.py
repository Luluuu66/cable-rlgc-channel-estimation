import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.utils import paths
from src.visualization.comparison import check_mix, collect, report, ROOT

if __name__ == "__main__":
    if "verify" in sys.argv:
        check_mix()
    results = collect()
    if (ROOT / "template.html").exists():
        report(results)
