"""Definitions for the `IcBLConstraints` class."""
from mosfit.modules.constraints.constraint import Constraint


# Important: Only define one ``Module`` class per file.


class IcBLConstraints(Constraint):
    """Hard constraints for the `icbl_shell` models.

    1. Nickel below 95% of the ejecta (the engine's limit).
    2. The shell is a minor outer component: menv < mejecta and eenv < E_k of the core.
    No magnetar energy check (unlike MOSFiT's `slsn` constraints): E_k is a free parameter here, not the
    sum of explosion and spin-down energy. Add one if fits run away to unphysical spins.

    A violation sets the score to -inf, which the likelihood maps to its floor.
    """

    _REFERENCES = []

    def process(self, **kwargs):
        """Process module."""
        m_ej = kwargs[self.key('mejecta')]
        ok = kwargs[self.key('mnickel')] < 0.95 * m_ej
        m_env = kwargs.get(self.key('menv'))
        if m_env is not None:
            ok = ok and m_env < m_ej and kwargs[self.key('eenv')] < kwargs[self.key('ekinetic')]
        return {self.key('score_modifier'): 0.0 if ok else -float('inf')}
