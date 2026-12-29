"""The decision log: what was decided, from what evidence, how confidently.

Every automatic step writes here.  The log is saved with the products and
can be read back; `overrides` given to `reduce` replace decisions and are
logged as such.
"""

import json
import numpy as np

__all__ = ['DecisionLog']


def _plain(v):
    """JSON-friendly copy of a value (numpy scalars/arrays, tuples, slices)."""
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

    Each entry has: step, subject, decision, confidence (0-1 or None),
    evidence (dict), source ('auto', 'header', 'override', 'default').
    """

    def __init__(self):
        self.entries = []

    def add(self, step, subject, decision, confidence=None, evidence=None, source='auto',
            note=None):
        e = {'step': step, 'subject': subject, 'decision': _plain(decision),
             'confidence': None if confidence is None else float(confidence),
             'evidence': _plain(evidence or {}), 'source': source}
        if note:
            e['note'] = note
        self.entries.append(e)
        return e

    def warn(self, step, subject, note, evidence=None):
        return self.add(step, subject, 'warning', evidence=evidence, source='auto', note=note)

    def find(self, step=None, subject=None):
        return [e for e in self.entries
                if (step is None or e['step'] == step) and (subject is None or e['subject'] == subject)]

    def last(self, step, subject):
        f = self.find(step, subject)
        return f[-1] if f else None

    def __len__(self):
        return len(self.entries)

    def __iter__(self):
        return iter(self.entries)

    def summary(self, steps=None):
        """A readable text summary."""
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
        from astropy.table import Table
        rows = [(e['step'], str(e['subject']), json.dumps(e['decision']),
                 np.nan if e['confidence'] is None else e['confidence'], e['source'],
                 e.get('note', ''), json.dumps(e['evidence'])) for e in self.entries]
        return Table(rows=rows, names=['step', 'subject', 'decision', 'confidence', 'source',
                                       'note', 'evidence'],
                     dtype=[str, str, str, float, str, str, str]) if rows else Table()

    def write(self, path):
        with open(path, 'w') as f:
            json.dump(self.entries, f, indent=1)

    @classmethod
    def read(cls, path):
        lg = cls()
        with open(path) as f:
            lg.entries = json.load(f)
        return lg
