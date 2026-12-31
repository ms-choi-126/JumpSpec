import os
import pathlib
import sys

os.environ["CUDA_VISIBLE_DEVICES"] = ""      # the tests run on the CPU, also on a machine with a GPU

sys.path.insert(0, str(pathlib.Path(__file__).parents[1] / "src"))
sys.path.insert(0, str(pathlib.Path(__file__).parent))
