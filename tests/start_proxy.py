"""Helper: start the Rampart proxy on port 8766 for smoke tests.
Config is set via env vars so auto_load() picks them up.
"""
import os
import sys
from pathlib import Path

# Must set env vars BEFORE importing proxy.app (which triggers auto_load on lifespan)
os.environ["RAMPART_ENABLE_EMBEDDING"] = "false"
os.environ["RAMPART_BLOCK_THRESHOLD"]  = "0.60"
os.environ["RAMPART_WARN_THRESHOLD"]   = "0.40"
os.environ["RAMPART_PROXY_PORT"]       = "8766"

sys.path.insert(0, str(Path(__file__).parent.parent))  # project root
sys.path.insert(0, "C:\\Users\\ashwi\\AppData\\Roaming\\Python\\Python314\\site-packages")

from proxy.app import app   # noqa: E402  (import after env-var setup)
import uvicorn

uvicorn.run(app, host="127.0.0.1", port=8766, log_level="info")
