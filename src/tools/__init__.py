"""Tool package: importing this package registers every native tool as a
side effect. Each domain lives in its own module — see registry.py's GROUP_*
constants for the canonical group names.
"""

import src.tools.editing  # noqa: F401
import src.tools.coding  # noqa: F401
import src.tools.research  # noqa: F401
import src.tools.system  # noqa: F401
