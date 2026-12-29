"""The automatic pipeline: `reduce` and the decision log."""

from .log import DecisionLog
from .reduce import reduce, Reduction

__all__ = ['reduce', 'Reduction', 'DecisionLog']
