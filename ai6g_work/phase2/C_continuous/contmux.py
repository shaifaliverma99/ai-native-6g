"""ContMux: ContinuousAllocEnv driven by the Mux mix process."""
import sys, pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from p2lib import *
from src.sixg.continuous import ContinuousAllocEnv
class ContMux(ContinuousAllocEnv):
    """ContinuousAllocEnv driven by the Mux slice-mix process (same trace rows, same slots)."""
    def __init__(self, df, kappa, phi, **kw):
        super().__init__(df, disciplines=4, **kw)
        self.kappa, self.phi = kappa, phi
        counts = np.bincount(self.sl, minlength=3).astype(float); self.pi0 = counts / counts.sum()
        self.pool = [np.flatnonzero(self.sl == g) for g in range(3)]; self._ep = None
    _draw_episode = MuxSliceEnv._draw_episode
    def reset(self, start=None):
        if self.kappa is None:
            return super().reset(start)
        self.t = 0; self._prev = (0.0, 1.0, np.zeros(3)); self._lag = None
        self._ep = self._draw_episode(); return self.observe()
    def _slot(self):
        if self.kappa is None: return super()._slot()
        k = self._ep[self.t]; return self.d[k] * self.load, self.l[k], self.s[k], self.sl[k]

