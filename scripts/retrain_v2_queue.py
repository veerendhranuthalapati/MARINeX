import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from ml.training.retrain_campaign_control import queue_loop

if __name__ == "__main__": queue_loop()
