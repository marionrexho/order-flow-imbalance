"""Put the project folder on the import path so scripts can `import ofi`."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
