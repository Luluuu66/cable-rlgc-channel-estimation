import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.training.mixed import main, data

if __name__ == "__main__":
    dataset = data()
    for level in sys.argv[1:]:
        main(level, dataset=dataset)
