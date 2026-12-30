"""Frozen activity rollout and shared few-example probe for v1."""
import numpy as np

def advance(net, reading):
    """Update activity with real inputs. All fitted parameters stay frozen."""
    if net.slow is not None:
        net.up += reading if net.mode == 'parallel' else net.fast.forecast
        if (net.tick + 1) % net.period == 0:
            frozen_step(net.slow, net.up/net.period)
            net.up.fill(0)
    frozen_step(net.fast, reading)
    net.tick += 1

def frozen_step(unit, value):
    unit.features = np.column_stack((value, unit.last, np.ones(len(value))))
    unit.last = value.copy()
    unit.forecast = (unit.features[:,None,:] @ unit.weights)[:,0].clip(-1,1)

class Probe:
    def __init__(self, inputs, y):
        self.mean = inputs.mean(0)
        self.offset = y.mean()
        x = inputs-self.mean
        self.weights = np.linalg.solve(x.T@x + np.eye(x.shape[1]), x.T@(y-self.offset))

    def __call__(self, inputs):
        return (inputs-self.mean)@self.weights + self.offset
