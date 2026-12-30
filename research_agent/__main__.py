"""Allow ``python -m research_agent``."""

import sys

from research_agent.cli import main

if __name__ == "__main__":
    sys.exit(main())
