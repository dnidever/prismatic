"""The decision log: what was decided, from what evidence, how confidently.

Every automatic step writes here.  The log is saved with the products and
can be read back; `overrides` given to :func:`~prismatic.reduce` replace
decisions and are logged as such.
"""

import json
import numpy as np

__all__ = ['DecisionLog']


def _plain(v):
    """Make a JSON-friendly copy of a value.

    Converts dict keys to str, tuples and arrays to lists, numpy scalars to
    Python scalars, slices to ``[start, stop]`` and non-finite floats to
    None, recursively.

    Parameters
    ----------
    v : object
        The value.

    Returns
    -------
    object
        The converted value; other types are returned unchanged.
    """
    if isinstance(v, dict):
        return {str(k): _plain(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_plain(x) for x in v]
    if isinstance(v, np.ndarray):
        return _plain(v.tolist())
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    if isinstance(v, (np.bool_,)):
        return bool(v)
    if isinstance(v, slice):
        return [v.start, v.stop]
    if isinstance(v, float) and not np.isfinite(v):
        return None
    return v


class DecisionLog:
    """An ordered list of decisions.

    Each entry is a dict with ``'step'``, ``'subject'``, ``'decision'``,
    ``'confidence'`` (0-1 or None), ``'evidence'`` (dict) and ``'source'``
    (``'auto'``, ``'header'``, ``'override'`` or ``'default'``), and
    optionally ``'note'``.  The log can be iterated over and has a length.

    Attributes
    ----------
    entries : list of dict
        The entries, in the order they were added.
    """

    def __init__(self):
        """Start an empty log."""
        self.entries = []

    def add(self, step, subject, decision, confidence=None, evidence=None, source='auto',
            note=None):
        """Add a decision.

        Parameters
        ----------
        step : str
            The pipeline step, e.g. ``'classify'``.
        subject : str
            What the decision is about, e.g. a frame name.
        decision : object
            The decision; converted with :func:`_plain`.
        confidence : float, optional
            Confidence from 0 to 1.  Default None.
        evidence : dict, optional
            Supporting measurements; converted with :func:`_plain`.  Default
            None (an empty dict).
        source : str, optional
            Where the decision came from.  Default ``'auto'``.
        note : str, optional
            A short explanation.  Default None (no note).

        Returns
        -------
        dict
            The new entry.
        """
        e = {'step': step, 'subject': subject, 'decision': _plain(decision),
             'confidence': None if confidence is None else float(confidence),
             'evidence': _plain(evidence or {}), 'source': source}
        if note:
            e['note'] = note
        self.entries.append(e)
        return e

    def warn(self, step, subject, note, evidence=None):
        """Add a warning.

        The entry has decision ``'warning'`` and source ``'auto'``.

        Parameters
        ----------
        step : str
            The pipeline step.
        subject : str
            What the warning is about.
        note : str
            The warning text.
        evidence : dict, optional
            Supporting measurements.  Default None.

        Returns
        -------
        dict
            The new entry.
        """
        return self.add(step, subject, 'warning', evidence=evidence, source='auto', note=note)

    def find(self, step=None, subject=None):
        """Find entries by step and subject.

        Parameters
        ----------
        step : str, optional
            Keep only entries of this step.  Default None (any).
        subject : str, optional
            Keep only entries about this subject.  Default None (any).

        Returns
        -------
        list of dict
            The matching entries, in order.
        """
        return [e for e in self.entries
                if (step is None or e['step'] == step) and (subject is None or e['subject'] == subject)]

    def last(self, step, subject):
        """Return the latest entry for a step and subject.

        Parameters
        ----------
        step : str
            The pipeline step.
        subject : str
            The subject.

        Returns
        -------
        dict or None
            The last matching entry, or None if there is none.
        """
        f = self.find(step, subject)
        return f[-1] if f else None

    def __len__(self):
        """Return the number of entries.

        Returns
        -------
        int
            The number of entries.
        """
        return len(self.entries)

    def __iter__(self):
        """Iterate over the entries.

        Returns
        -------
        iterator of dict
            The entries, in order.
        """
        return iter(self.entries)

    def summary(self, steps=None):
        """Make a readable text summary.

        Entries are listed under a ``[step]`` header each time the step
        changes, one per line: subject, decision, confidence (as a percentage),
        source (if not ``'auto'``) and note.

        Parameters
        ----------
        steps : sequence of str, optional
            Include only these steps.  Default None (all).

        Returns
        -------
        str
            The summary.
        """
        lines = []
        cur = None
        for e in self.entries:
            if steps is not None and e['step'] not in steps:
                continue
            if e['step'] != cur:
                cur = e['step']
                lines.append('[{:s}]'.format(cur))
            conf = '' if e['confidence'] is None else ' ({:.0%})'.format(e['confidence'])
            src = '' if e['source'] == 'auto' else ' [{:s}]'.format(e['source'])
            dec = e['decision']
            if isinstance(dec, (dict, list)):
                dec = json.dumps(dec)
            s = '  {:s}: {}{}{}'.format(str(e['subject']), dec, conf, src)
            if e.get('note'):
                s += ' - ' + e['note']
            lines.append(s)
        return '\n'.join(lines)

    def to_table(self):
        """Convert the log to an astropy table.

        Decisions and evidence are stored as JSON strings and a missing
        confidence as NaN.

        Returns
        -------
        astropy.table.Table
            One row per entry, with columns step, subject, decision,
            confidence, source, note and evidence; an empty table if the log is
            empty.
        """
        from astropy.table import Table
        rows = [(e['step'], str(e['subject']), json.dumps(e['decision']),
                 np.nan if e['confidence'] is None else e['confidence'], e['source'],
                 e.get('note', ''), json.dumps(e['evidence'])) for e in self.entries]
        return Table(rows=rows, names=['step', 'subject', 'decision', 'confidence', 'source',
                                       'note', 'evidence'],
                     dtype=[str, str, str, float, str, str, str]) if rows else Table()

    def write(self, path):
        """Write the log to a JSON file.

        Parameters
        ----------
        path : str
            Output file name.
        """
        with open(path, 'w') as f:
            json.dump(self.entries, f, indent=1)

    @classmethod
    def read(cls, path):
        """Read a log written by :meth:`write`.

        Parameters
        ----------
        path : str
            The JSON file.

        Returns
        -------
        DecisionLog
            The log.
        """
        lg = cls()
        with open(path) as f:
            lg.entries = json.load(f)
        return lg
