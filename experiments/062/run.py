import numpy as np,json,importlib.util
from pathlib import Path
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'060/run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
def world(seed,change):
    rng=np.random.default_rng(seed)
    dev=rng.permutation(48)//4
    N=12288
    def signs(d,p):return 1.-2*(rng.random((N+1,d))<p)
    latent=signs(3,.05).cumprod(0)*rng.choice([-1,1],3)
    a=np.arange(12)//4;b=(a+np.arange(12)%4)%3 if change else a
    signal=latent[:,a]
    signal[4096:8192]=latent[4096:8192,b]
    clean=(signal*signs(12,.18))[:,dev]*signs(48,.15)
    x=clean+signs(4,.5)[:,dev%4]
    diff=dev[:,None]!=dev
    ids=np.array([np.where(dev==d)[0] for d in range(12)])
    ix=np.triu_indices(48,1)
    G=np.zeros((48,48));H=G.copy()
    blocks=[];samples=[]
    for n in range(0,N,64):
        truth=(b if 4096<=n<8192 else a)[dev]
        t=n+np.arange(64)
        target=ids[t%12]
        y=(clean[t[:,None]+1,target]+1)/2
        inp=x[t].copy();np.put_along_axis(inp,target,0,axis=1)
        preds=dict(half=np.zeros_like(y))
        scores={}
        if n:
            u=x[max(0,n-65):n]
            G+=u[:-1].T@u[:-1];H+=u[:-1].T@u[1:]
            v=x[max(0,n-2048):n]
            g=v[:-1].T@v[:-1];h=v[:-1].T@v[1:]
            if n<=2048:assert np.array_equal(g,G) and np.array_equal(h,H)
            recent=m.group(h.T,.5)
            if n<=2048:fixed=recent.copy()
            for k,c in dict(recent=recent,fixed=fixed,lifetime=m.group(H.T,.5),given=truth).items():
                L,R=(G,H) if k=='lifetime' else (g,h)
                W=((c[:,None]==c)&diff).astype(float)
                coeff=(W*R).sum(0)/np.maximum((W*(L@W)).sum(0),1e-12)
                preds[k]=np.take_along_axis(inp@(W*coeff),target,axis=1)
                scores[k]=float(((c[:,None]==c)==(truth[:,None]==truth))[ix].mean())
            W=np.zeros_like(g)
            for d,j in enumerate(ids):
                i=np.where(dev!=d)[0]
                W[np.ix_(i,j)]=np.linalg.solve(g[np.ix_(i,i)]+10*np.eye(44),h[np.ix_(i,j)])
            preds['ridge']=np.take_along_axis(inp@W,target,axis=1)
        else:
            for k in ['recent','fixed','lifetime','given','ridge']:preds[k]=preds['half']
        p={k:(z.clip(-1,1)+1)/2 for k,z in preds.items()}
        blocks.append(dict(errors={k:float(((z-y)**2).mean()) for k,z in p.items()},pairs=scores))
        if n%4096 in [64,512,2048,4032]:
            samples.append(dict(tick=n,ids=target[0].tolist(),input=inp[0].astype(int).tolist(),actual=y[0].astype(int).tolist(),
                outputs={k:z[0].round(6).tolist() for k,z in p.items()},recent=recent.tolist(),fixed=fixed.tolist(),given=truth.tolist()))
    def avg(rows):return {k:float(np.mean([r['errors'][k] for r in rows])) for k in p}
    return dict(blocks=blocks,samples=samples,all=avg(blocks),phases=[dict(early=avg(blocks[j:j+8]),late=avg(blocks[j+40:j+64]),all=avg(blocks[j:j+64])) for j in [0,64,128]])
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,change=world(i,True),steady=world(i,False)) for i in range(1200,1220)]))
