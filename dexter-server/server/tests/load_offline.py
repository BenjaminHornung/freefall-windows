import sys
from pathlib import Path

from dexter_model.episode import PixelSize
from dexter_server.runner import ModelRunner

width, height = map(int, sys.argv[2].split("x"))
runner = ModelRunner.load(Path(sys.argv[1]), "cpu", (PixelSize(width, height),))
sys.stdout.write(f"{runner.served.grids}\n")
