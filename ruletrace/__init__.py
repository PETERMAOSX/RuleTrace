"""RuleTrace: rule-compiled, music-anchored, traceable quality assessment of choreographed routines.

The package turns a written rule document plus a reference recording ("choreography pack") into a
zero-shot assessor: every verdict is traced back to one sentence of the document and one instant of the video.
"""
__version__ = "0.1.0"

from .pack import Pack  # noqa: F401
