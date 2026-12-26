# muqip-qcp-neutral-atoms-project-library

Helper code for the course project *SWAP or shuttle? Noise-aware routing on neutral-atom quantum processors*.

It compiles QFT, QAOA and Grover benchmarks with the hybrid mapper of [MQT QMAP](https://github.com/munich-quantum-toolkit/qmap) under three routing strategies (SWAP, atom transport, hybrid), sweeps hardware parameters and draws the figures of the report notebook, which is distributed separately.

| File | Content |
|---|---|
| `na_routing.py` | Architecture, circuits, compilation, metrics and figures |
| `requirements.txt` | Pinned dependencies (tested with Python 3.13) |
| `fonts/` | Typeface used in the figures |

## Use from a notebook (e.g. Google Colab)

```python
import subprocess, sys
subprocess.run(["git", "clone", "-q", "https://github.com/PabloGonzalezSegarra/muqip-qcp-neutral-atoms-project-library.git"], check=True)
subprocess.run([sys.executable, "-m", "pip", "install", "-q", "-r", "muqip-qcp-neutral-atoms-project-library/requirements.txt"], check=True)
sys.path.insert(0, "muqip-qcp-neutral-atoms-project-library")
from na_routing import *
```

The module was generated with AI assistance (Claude, Anthropic) and reviewed by the group.
