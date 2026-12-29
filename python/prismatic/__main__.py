"""Allow ``python -m prismatic <command> ...``."""
import sys

from .cli import main

sys.exit(main())
