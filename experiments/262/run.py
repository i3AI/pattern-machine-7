from pathlib import Path
import numpy as np,runpy,json
here=Path(__file__).resolve().parent
prev=runpy.run_path(str(here.parent/'261/run.py'))
base=prev['base'];one=prev['one'];norm=prev['norm'];P=prev['P']
def split(g,x):
    d=abs(x[:,None]-x[None,:]).sum(-1)
    if d.ndim==3:d=d.max(-1)
    d[g[:,None]!=g]=2
    return base['cluster'](d/2)
def joint(first,light,last):
    return (first[:,:,None,:]*np.stack([1-light,light]))@last
def solve(C,T,s,lights,goals):
    B,R=base['estimate'](C);W=C.sum(1);V=norm(W);H=T.mean(1)
    g=prev['solve'](C,s,T@H@H@H,goals)['timed']['groups']
    def table(m,light):
        U=[one(i) for i in m];F=np.stack([norm(U[0].T@C[:,a]@U[1]) for a in range(2)],1)
        Z=norm(U[1].T@W@U[2]);D=norm(U[2].T@W@U[3]);L=norm(U[3].T@W)
        freq=norm(U[2].T*C.sum((1,2)))@light
        return joint((F@Z)[m[0]],freq,D@L),F.size+Z.size+D.size+L.size+freq.size
    models={}
    for i,lamp in enumerate(lights):
        light=.1+.8*lamp
        J=joint(T@H,light,H@H);p=J.sum(-1);truth=norm(J);v=truth@goals
        def add(k,q,ms=None,stored=0):
            q=norm(q);assert np.allclose(q.sum(-1),1)
            pred=q@goals
            loss=(((q-truth)**2).sum(-1)*p).sum(2).mean()
            regret=((np.maximum(v,1-v)-np.where(pred>=.5,v,1-v))*p[:,:,:,None]).sum(2).mean()
            m=models.setdefault(k,dict(error=[],regret=[],sizes=[],stored=[]))
            m['error'].append(loss);m['regret'].append(regret)
            m['sizes'].append([int(a.max()+1) for a in ms] if ms is not None else [])
            m['stored'].append(stored)
            if not i:m.update(prob=q[:2],values=pred[:2,:,:,0])
        a,b,c,d=g
        c1=np.unique(2*c+lamp,return_inverse=True)[1]
        b1=split(b,V@one(c1));a1=split(a,B@one(b1));d1=split(d,R.sum(1)@one(c1))
        for k,m in [('freeze',g),('local',[a,b,c1,d]),('before',[a1,b1,c1,d]),('after',[a,b,c1,d1]),('both',[a1,b1,c1,d1])]:
            Q,cost=table(m,light);add(k,Q,m,cost)
            if k=='freeze':add('ignore',np.repeat(Q.sum(2,keepdims=True),2,axis=2),m,cost-len(np.unique(c)))
        add('full',joint(B@V,light,V@V),[np.arange(64)]*4,B.size+V.size+64)
        for k,x in [('originalBound',a),('revisedBound',a1)]:
            A=one(x);add(k,(A@(norm(A.T)@J.reshape(64,-1))).reshape(J.shape),[x])
        for k in ('freeze','ignore','local','after','before','both'):
            bound='revisedBound' if k in ('before','both') else 'originalBound'
            assert models[k]['error'][-1]+1e-10>=models[bound]['error'][-1]
        if not i:demo=dict(truth=truth[:2],target=v[:2,:,:,0],reading=p[:2],goal=goals[:,0],lamp=lamp)
    for m in models.values():
        for k in ('error','regret','stored','sizes'):m[k]=np.mean(m[k],axis=0)
    e={k:m['error'] for k,m in models.items()}
    checks=[e['both']<=.2*e['ignore'],e['both']<=e['full']+.002,e['both']+.002<=min(e['before'],e['after'])]
    return dict(models=models,checks=checks,passBoth=all(checks),need=bool(e['originalBound']>=.005),demo=demo)
def run(seed):
    rng=np.random.default_rng(seed);s=rng.permutation(64);T=P[s][:,:,s];C,_=base['sample'](T,rng)
    lights=[(rng.permutation(64)<32).astype(int) for _ in range(8)]
    goals=np.array([rng.permutation(64)<32 for _ in range(16)]).T.astype(float)
    return dict(seed=seed,learned=solve(C,T,s,lights,goals),exact=solve(T,T,s,lights,goals))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(16200,16220)],default=lambda x:x.tolist(),allow_nan=False))
