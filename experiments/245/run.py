import ctypes as ct,subprocess,tempfile,itertools,json,runpy
import numpy as np
from pathlib import Path
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'244/run.py'))
def solver(path):
    lib=Path(path)/'libgroups.so'
    subprocess.run(['clang++','-std=c++17','-O3','-fPIC','-shared',str(here/'partition.cpp'),'-o',str(lib)],check=True)
    fun=ct.CDLL(str(lib)).partition
    fun.restype=ct.c_double;fun.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p]
    def solve(cost):
        n=int(np.log2(len(cost)));g=np.zeros(n,np.int32);C=np.ascontiguousarray(cost,dtype=np.float64)
        loss=fun(n,C.ctypes.data,g.ctypes.data)
        assert len(np.unique(g))==4
        assert abs(sum(C[sum(1<<i for i in np.flatnonzero(g==k))] for k in range(4))-loss)<1e-10
        return g,loss
    r=np.random.default_rng(245)
    for n in [5,6,7]:
        C=r.random(2**n)
        optimum=min(sum(C[sum(1<<i for i,k in enumerate(z) if k==h)] for h in range(4)) for z in itertools.product(range(4),repeat=n) if len(set(z))==4)
        assert abs(solve(C)[1]-optimum)<1e-10
    return solve
def costs(W,J):
    def sums(x):
        y=np.zeros((65536,16))
        for i in range(16):y[1<<i:2<<i]=y[:1<<i]+x[i]
        return y
    w=sums(W);j=np.minimum(w,sums(J))
    return a['entropy'](w,j).sum(1).clip(min=0)
def run(row,solve):
    seed=row['seed'];w,joint=a['process'](seed);low=np.array(row['low']);idx=np.array(row['inputs']);I=np.arange(256)
    out=dict(seed=seed,inputs=idx,truth=row['truth'],models={},maps={})
    for d,j in enumerate(joint.T):
        def record(k,code,context=None):
            u=code if context is None else code+4*context
            W,J=a['reduce'](w,j,u);J=np.minimum(W,J)
            loss=a['entropy'](W,J).sum();pr=np.divide(J,W,out=np.full_like(W,.5),where=W>0)
            out['models'].setdefault(k,[]).append(dict(bits=loss,code=code[idx],prob=pr[u[idx]]))
            return loss
        raw=record('full',I);best=record('best',a['optimum'](w,j,I))
        for role,x,c in [('older',I//16,I%16),('recent',I%16,I//16)]:
            order=np.argsort(x*16+c)
            C=costs(w[order].reshape(16,16),j[order].reshape(16,16))
            g,loss=solve(C);out['maps'].setdefault(role,[]).append(g)
            local=record(role,g[x],c);trained=record(role+'Learned',low[x],c)
            u=np.zeros(256,int)
            for h in range(16):
                sel=c==h
                if w[sel].sum()>0:u[sel]=a['optimum'](w[sel],j[sel],x[sel])
            informed=record(role+'Informed',u,c)
            assert abs(loss-local)<1e-10 and raw<=informed+1e-10 and informed<=local+1e-10 and local<=trained+1e-10
            v=out['models'][role][d];v.update(decisive=bool(local-best>=.02),help=bool(local-informed>=.02))
    return out
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as path:
        solve=solver(path)
        rows=[run(o['cycle']|{'seed':o['seed']},solve) for o in json.loads((here.parent/'243/results.json').read_text())]
        (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))

