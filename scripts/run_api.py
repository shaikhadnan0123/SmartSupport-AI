"""Run the SmartSupport AI FastAPI server locally."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import uvicorn

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from smartsupport.config import load_project_env  # noqa: E402


def main() -> None:
    load_project_env()
    host = os.environ.get("HOST", "127.0.0.1")
    port = int(os.environ.get("PORT", "8000"))
    print(f"SmartSupport AI Dashboard: http://127.0.0.1:{port}")
    uvicorn.run("smartsupport.api.app:app", host=host, port=port, reload=False)


if __name__ == "__main__":
    main()
