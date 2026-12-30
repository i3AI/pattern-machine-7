"""PM7 001. Run with Python 3.13 and NumPy. Writes results beside this file."""
import json
from pathlib import Path
import numpy as np

ACTIONS = np.array([-2, -1, 1, 2])
PAIRS = np.indices((48, 4)).reshape(2, -1).T
TRAIN = PAIRS[(PAIRS[:, 0] < 32) & (PAIRS[:, 0] % 4 != PAIRS[:, 1])]
HELD = PAIRS[(PAIRS[:, 0] < 32) & (PAIRS[:, 0] % 4 == PAIRS[:, 1])]
NEW = PAIRS[PAIRS[:, 0] >= 32]


def observe(textures, pairs, probe, query, blind=False):
    texture, gain = pairs.T
    gain = gain + 1
    n = len(gain)
    frames = np.zeros((n, 2, 5, 13))
    cart = textures[texture]
    frames[:, 0, :, 4:9] = cart
    offset = 4 + (0 if blind else gain * probe)
    frames[np.arange(n)[:, None], 1, :, np.asarray(offset).reshape(-1, 1)
           + np.arange(5)] = cart.transpose(0, 2, 1)
    x = np.column_stack((frames.reshape(n, -1), probe))
    return x, np.eye(4)[query], 8 + gain * ACTIONS[query]


def init(seed):
    rng = np.random.default_rng(seed)
    params = []
    for a, b in [(131, 64), (64, 2), (6, 32), (32, 17)]:
        params.extend([rng.normal(0, np.sqrt(2 / (a+b)), (a, b)), np.zeros(b)])
    return params


def forward(p, x, q, binary):
    w, b, u, c, v, d, r, e = p
    h = np.maximum(0, x @ w + b)
    soft = np.tanh(h @ u + c)
    z = np.where(soft >= 0, 1., -1.) if binary else soft
    inp = np.column_stack((z, q))
    f = np.maximum(0, inp @ v + d)
    logits = f @ r + e
    prob = np.exp(logits - logits.max(1, keepdims=True))
    prob /= prob.sum(1, keepdims=True)
    return prob, z, (x, h, soft, inp, f)


def backward(p, cache, prob, y):
    x, h, soft, inp, f = cache
    delta = prob.copy()
    delta[np.arange(len(y)), y] -= 1
    delta /= len(y)
    df = (delta @ p[6].T) * (f > 0)
    ds = (df @ p[4].T)[:, :2] * (1 - soft**2)
    dh = (ds @ p[2].T) * (h > 0)
    return [g for a, b in [(x, dh), (h, ds), (inp, df), (f, delta)]
            for g in (a.T @ b, b.sum(0))]


def metrics(prob, y):
    return np.array([(prob.argmax(1) == y).mean(),
                     -np.log(prob[np.arange(len(y)), y]).mean()])


def evaluate(p, textures, binary):
    out = {}
    for name, pairs in [('seen', TRAIN), ('held', HELD), ('blind', NEW), ('new', NEW)]:
        x, q, y = observe(textures, np.repeat(pairs, 8, axis=0),
                          np.tile(np.repeat([-1, 1], 4), len(pairs)),
                          np.tile(np.arange(4), 2 * len(pairs)), name == 'blind')
        prob, z, _ = forward(p, x, q, binary)
        acc, loss = metrics(prob, y)
        out[name] = dict(accuracy=acc, nll=loss)
    codes = z.reshape(16, 4, 2, 4, 2)[:, :, :, 0]
    dist = lambda a, b: np.linalg.norm(a - b, axis=-1)
    same = np.stack([dist(codes, np.roll(codes, i, axis=0)) for i in range(1, 16)])
    diff = np.stack([dist(codes, np.roll(codes, i, axis=1)) for i in range(1, 4)])
    def win(a, b):
        return np.mean((a < b) + 0.5 * (a == b))
    out['triplet'] = win(same[:, None], diff[None])
    out['opposite_probe_triplet'] = win(dist(codes, codes[:, :, ::-1]), diff)
    if binary:
        ids = (codes[..., 0] > 0) * 2 + (codes[..., 1] > 0)
        out['code_counts_by_gain'] = [np.bincount(row.ravel(), minlength=4).tolist()
                                      for row in ids.transpose(1, 0, 2)]
    return out


def run(seed, binary):
    rng = np.random.default_rng(seed)
    textures = rng.uniform(.15, 1., (48, 5, 5))
    p = init(100 + seed)
    m, v = [[np.zeros_like(w) for w in p] for _ in range(2)]
    stream = []
    for step in range(1, 2001):
        x, q, y = observe(textures, TRAIN[rng.integers(len(TRAIN), size=64)],
                          rng.choice([-1, 1], 64), rng.integers(4, size=64))
        prob, _, cache = forward(p, x, q, binary)
        stream.append(metrics(prob, y))
        for i, g in enumerate(backward(p, cache, prob, y)):
            m[i] = .9*m[i] + .1*g
            v[i] = .999*v[i] + .001*g*g
            p[i] -= .003 * (m[i]/(1-.9**step)) / (np.sqrt(v[i]/(1-.999**step))+1e-8)
    out = evaluate(p, textures, binary)
    out['stream_acc_nll_per_200_batches'] = np.mean(np.reshape(stream, (10, 200, 2)), 1).tolist()
    return out


if __name__ == '__main__':
    rows = []
    for seed in range(5):
        for binary in [False, True]:
            row = dict(seed=seed, binary=binary, **run(seed, binary))
            print(seed, binary, row['new'], row['triplet'], flush=True)
            rows.append(row)
    Path(__file__).with_name('results.json').write_text(json.dumps(rows, indent=2)+'\n')
