"""python -m driver  ->  AnyChip MCP server (stdio)."""
from __future__ import annotations

import sys

from driver.server import main

if __name__ == "__main__":
    sys.exit(main())
