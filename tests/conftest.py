import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "cpu"))                       # golden_cases, golden_io
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "src"))      # the package, without installing it
os.environ.setdefault("MPLBACKEND", "Agg")
