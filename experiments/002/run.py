"""Paired controls for Experiment 001. No updates on evaluation examples."""
from pathlib import Path
import sys
import json
import numpy as np
from importlib.util import spec_from_file_location, module_from_spec

HERE = Path(__file__).resolve().parent
def load(name):
    spec = spec_from_file_location('exp'+name, HERE.parent/name/'run.py')
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    return module

base = load('001')
conditions = ['fixed_pair','fixed_last','random_last','random_pair','random_align']


def inputs(textures, pairs, probe, query, shifts, mode):
    x, q, y = base.observe(textures, pairs, probe, query)
    frames = x[:, :130].reshape(-1, 2, 5, 13)
    if mode.startswith('random'):
        order = (np.arange(13) - shifts[:, None]) % 13
        frames[:] = np.take_along_axis(frames, order[:, None, None, :], axis=3)
    if mode.endswith('last'):
        x[:, :65] = 0
    if mode.endswith('align'):
        a, b = frames[:, 0], frames[:, 1]
        scores = np.stack([np.einsum('ijk,ijk->i', np.roll(a, d, axis=2), b)
                           for d in range(13)], axis=1)
        scores /= np.sum(a*a, axis=(1,2))[:, None]
        x[:, :130] = 0
        x[:, :13] = scores
    return x, q, y


def update(params, m, v, step, gradients):
    for i, g in enumerate(gradients):
        m[i] = .9*m[i] + .1*g
        v[i] = .999*v[i] + .001*g*g
        params[i] -= .003*(m[i]/(1-.9**step))/(np.sqrt(v[i]/(1-.999**step))+1e-8)


def run(seed, mode):
    rng, camera = np.random.default_rng(seed), np.random.default_rng(500+seed)
    textures = rng.uniform(.15, 1., (48, 5, 5))
    params = base.init(100+seed)
    m,v = [[np.zeros_like(w) for w in params] for _ in range(2)]
    history = []
    for step in range(1,2001):
        x,q,y = inputs(textures, base.TRAIN[rng.integers(96,size=64)],
                       rng.choice([-1,1],64), rng.integers(4,size=64),
                       camera.integers(13,size=64), mode)
        prob,_,cache = base.forward(params,x,q,False)
        history.append(base.metrics(prob,y))
        update(params,m,v,step,base.backward(params,cache,prob,y))
    hits,loss = [],[]
    for shift in range(13 if mode.startswith('random') else 1):
        x,q,y = inputs(textures,np.repeat(base.NEW,8,axis=0),
                       np.tile(np.repeat([-1,1],4),64), np.tile(np.arange(4),128),
                       np.full(512,shift), mode)
        prob,_,_ = base.forward(params,x,q,False)
        hits.append((prob.argmax(1)==y).reshape(16,4,8))
        loss.append(base.metrics(prob,y)[1])
    hits = np.array(hits)
    return dict(seed=seed,mode=mode,accuracy=hits.mean(),nll=np.mean(loss),
                per_shift=hits.mean(axis=(1,2,3)).tolist(),
                per_gain=hits.mean(axis=(0,1,3)).tolist(),
                all_correct=hits.all(axis=0).mean(),
                stream=np.mean(np.reshape(history,(10,200,2)),axis=1).tolist())


if __name__=='__main__':
    old=json.loads((HERE.parent/'001/results.json').read_text())
    rows=[]
    for seed in range(5):
        for mode in conditions:
            r=run(seed,mode)
            if mode=='fixed_pair':
                np.testing.assert_allclose(r['accuracy'],old[2*seed]['new']['accuracy'])
                np.testing.assert_allclose(r['nll'],old[2*seed]['new']['nll'])
            if mode=='random_last':
                assert r['accuracy']==.25
            rows.append(r)
            print(seed,mode,round(r['accuracy'],4),round(min(r['per_gain']),4),flush=True)
    (HERE/'results.json').write_text(json.dumps(rows,indent=2)+'\n')
