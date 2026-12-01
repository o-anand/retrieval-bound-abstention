import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))      # `import rba` works without `pip install -e .`
sys.path.insert(0, str(ROOT / "examples"))  # paper_table2.load_policies
