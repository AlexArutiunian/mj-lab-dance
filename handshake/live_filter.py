"""Time-aware causal One Euro filter for continuous joint positions."""
import numpy as np


class JointFilter:
    def __init__(self, min_cutoff=1.5, beta=.5):
        self.min_cutoff=min_cutoff
        self.beta=beta
        self.x=self.raw=self.derivative=self.t=None

    def __call__(self, value, timestamp):
        value=np.asarray(value,dtype=float)
        if not np.isfinite(value).all():
            raise ValueError('Nonfinite joint positions')
        if self.t is None or timestamp-self.t>.25:
            self.x=value.copy();self.raw=value.copy()
            self.derivative=np.zeros_like(value);self.t=timestamp
            return value.copy()
        dt=max(1e-4,timestamp-self.t);self.t=timestamp
        alpha=lambda cutoff:1./(1.+1./(2*np.pi*cutoff*dt))
        a=alpha(1.)
        self.derivative=a*(value-self.raw)/dt+(1-a)*self.derivative
        self.raw=value.copy()
        a=alpha(self.min_cutoff+self.beta*np.abs(self.derivative))
        self.x=a*value+(1-a)*self.x
        return self.x.copy()
