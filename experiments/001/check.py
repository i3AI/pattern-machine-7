"""Check the world, experimental split, differentiable gradients and saved results."""
import json
from pathlib import Path
import numpy as np
from run import TRAIN, HELD, NEW, ACTIONS, observe, forward, backward, init, metrics, run

assert len(set(map(tuple, np.vstack([TRAIN, HELD, NEW])))) == 48 * 4
assert (len(TRAIN), len(HELD), len(NEW)) == (96, 32, 64)
textures = np.random.default_rng(42).uniform(.15, 1., (48, 5, 5))
pairs = np.repeat(NEW, 8, axis=0)
probe = np.tile(np.repeat([-1, 1], 4), len(NEW))
query = np.tile(np.arange(4), 2 * len(NEW))
x, q, y = observe(textures, pairs, probe, query)
blind, _, _ = observe(textures, pairs, probe, query, True)
assert (blind[:, :65] == blind[:, 65:130]).all()
assert (np.ptp(blind.reshape(16, 4, 8, -1), axis=1) == 0).all()
# Recover the gain from the images alone via the left edge of the silhouette.
edges = (x[:, :-1].reshape(-1, 2, 5, 13).sum(2) > 0).argmax(2)
gain = (edges[:, 1] - edges[:, 0]) * probe
assert np.array_equal(8 + gain * ACTIONS[q.argmax(1)], y)

p = init(101)
x, q, y = x[::13], q[::13], y[::13]
prob, _, cache = forward(p, x, q, False)
grads = backward(p, cache, prob, y)
def loss():
    return metrics(forward(p, x, q, False)[0], y)[1]
for w, g in zip(p, grads):
    i = np.unravel_index(abs(g).argmax(), g.shape)
    old = w[i]
    w[i] = old + 1e-6
    high = loss()
    w[i] = old - 1e-6
    low = loss()
    w[i] = old
    np.testing.assert_allclose((high - low) / 2e-6, g[i], atol=1e-7)
print('Splits, blind inputs, image oracle and continuous gradients passed.')
rows = json.loads(Path(__file__).with_name('results.json').read_text())
assert len(rows) == 10
for i, row in enumerate(rows):
    assert (row['seed'], row['binary']) == (i // 2, bool(i % 2))
    actual = run(row['seed'], row['binary'])
    for key, value in actual.items():
        if isinstance(value, dict):
            for m in value:
                np.testing.assert_allclose(value[m], row[key][m], atol=1e-8)
        else:
            np.testing.assert_allclose(value, row[key], atol=1e-8)
print('All ten runs reproduced.')
