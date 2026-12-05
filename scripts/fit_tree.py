from pathlib import Path
import sys
from runner.cli import load
from runner.train import train

if __name__=='__main__':
    train(load(Path(sys.argv[1])))
