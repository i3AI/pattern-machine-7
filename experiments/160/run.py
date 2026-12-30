from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'159/run.py'))
base,cluster,canon=[a[k] for k in ['base','cluster','canon']]
def evidence(s):
    v=s*np.log(4)/2
    return np.logaddexp(v,-v)-np.log(2)
def post(s):return 1/(1+np.exp(-s*np.log(4)))
def solve(ms,t,x,v,test):
    def count(g):
        group=np.unique(g,return_inverse=True)[1];index=group[x]*64+t[x]
        score=np.bincount(index,weights=2*v-1,minlength=(group.max()+1)*64)
        return evidence(score).sum(),group
    scores=[count(g) for g in ms];idx=int(np.argmax([p[0] for p in scores]));g=scores[idx][1]
    out=np.full((3,len(test)),.5);direct=np.zeros(len(test),bool)
    for c in np.unique(t[test]):
        q=t[test]==c;u=g[test[q]];b=t[x]==c;n=g.max()+1
        def C(mask):return np.bincount(g[x[mask]],minlength=n),np.bincount(g[x[mask]],weights=2*v[mask]-1,minlength=n)
        N,S=C(b);M,T=C(~b)
        direct[q]=N[u]>0;out[:,q]=post(S[u])
        present=np.where(M>0)[0];z=post(T[present]);pool=np.zeros(n)
        if len(present):
            groups=cluster(np.stack([z,1-z],1));pool[present]=np.bincount(groups,weights=S[present])[groups]
        prob=1/(1+np.exp(np.clip((evidence(S-T)-evidence(S+T)).sum(),-700,700)))
        rel=prob*post(T)+(1-prob)*post(-T)
        out[1,q]=np.where(N[u]>0,post(S[u]),post(pool[u]))
        out[2,q]=np.where(N[u]>0,post(S[u]),rel[u])
    return idx,direct,out
def run(seed):
    z=base(seed,True);r=np.random.default_rng(seed+90000);x=z['stream'][:4097]
    t=cluster(np.bincount(x[:-1]*2+(x[:-1]!=x[1:]),minlength=128).reshape(64,2))
    h=(z['true']>.6).astype(int);m=z['maps'];end=np.unique(m['given'][4],return_inverse=True)[1];cell=2*end+h
    choices=[j for j in range(8) if j in cell and j^1 in cell]
    methods=dict(repeat=(m['change'],t),flat=(m['jump'],t),given=([end],h))
    result=dict(seed=seed,stream=x,maps=methods,shared=[],independent=[])
    for trial in range(32):
        missing=r.choice(choices);test=np.where(cell==missing)[0];train=np.tile(np.where(cell!=missing)[0],4)
        action=r.integers(2,size=len(train));noise=r.random(len(train))<.2
        for w,y in [('shared',r.integers(2,size=4)[end]^(h*r.integers(2))),('independent',r.integers(2,size=8)[cell])]:
            v=y[train]^noise;row=dict(train=train,actions=action,rewards=(action==v).astype(int),test=test,target=y[test],models={})
            for key,(ms,timing) in methods.items():
                i,d,out=solve(ms,timing,train,v,test)
                for k,p in zip(['lookup','group','relation'],out):
                    acc=np.where(abs(p-.5)<1e-12,.5,(p>.5)==y[test]).mean()
                    row['models'][key+'_'+k]=dict(index=i,direct=d,coverage=d.mean(),pred=p,accuracy=acc,reward=.2+.6*acc,error=((p-y[test])**2).mean(),confidence=np.maximum(p,1-p).mean())
            result[w].append(row)
    result['mean']={w:{k:{s:np.mean([t['models'][k][s] for t in result[w]]) for s in ['accuracy','error','confidence','reward','coverage']} for k in row['models']} for w in ['shared','independent']}
    return result
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(6200,6220)],default=lambda x:x.tolist(),allow_nan=False))
