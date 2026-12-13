"""The arena's official grader. It is not copied into this repository (Microtensor licence): this module loads it from
the installed microtensor-subnet package, so `import official_docparse as G` gives the validator's own code."""
import sys
from microtensor_subnet.validator import docparse as _official

sys.modules[__name__] = _official
