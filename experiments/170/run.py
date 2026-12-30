from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
old=runpy.run_path(str(here.parent/'167/run.py'));a=old['a'];evaluate=old['evaluate']
def plan(c,maps,goals,true):
    v=goals;policy=[];steps=[];values=[goals]
    for before,g,bit in maps:
        b=np.arange(2)[None,:]^bit[:,None]
        p=a['prob'](a['pool'](a['compress'](c[np.arange(64)[:,None],b],before),g))
        q=(v@p.reshape(-1,v.shape[1]).T).reshape(len(v),-1,2);v=q.max(2)
        policy.append(q.argmax(2)[:,g]^bit);values.append(v[:,g])
        full=a['compress'](true[np.arange(64)[:,None],b],before)
        closure=max(np.abs(full[g==i,None]-full[g==i][None]).sum(3).max()/2 for i in range(len(p)))
        steps.append([len(p),int(np.count_nonzero(p)),closure])
    return np.array(policy),values,steps
def run(seed):
    r=np.random.default_rng(seed);p=r.permutation(64);inv=np.argsort(p);rev=r.permutation(64)<32;affected=r.permutation(64)<16
    true=np.zeros((64,2,64))
    for u in range(64):
        for b in [0,1]:
            for e in [0,1]:true[p[u],b,p[(u*2)%64+((u%2)^b^e^int(rev[p[u]]))]]=[.8,.2][e]
    actions=r.integers(2,size=12800);initial=r.integers(64);noise=r.random(len(actions))<.2;reroute=r.random(4608)<.5;goals=r.random((64,64))
    def step(j,i,swap,route):
        u=inv[j];z=(2*u)%64+((u%2)^int(actions[i])^int(noise[i])^int(rev[j])^int(swap))
        return p[z^(2 if route else 0)]
    x=[initial]
    for i in range(8192):x.append(step(x[-1],i,0,0))
    c=np.zeros_like(true);np.add.at(c,(x[:-1],actions[:8192],x[1:]),1);P=a['prob'](c)
    assert (P>0).sum()==256
    raw=a['learn'](c,'raw');each=a['learn'](c,'each')
    altered=true.copy();altered[affected]=.5*(true[affected]+true[affected][:,:,p[inv^2]])
    out=dict(seed=seed,train=x,actions=actions[:10240],goal=goals[0])
    for w in ['stable','changed']:
        env=true if w=='stable' else altered
        z=[x[-1]];history=[[] for _ in range(64)]
        for j,b,k in zip(x[:-1],actions,x[1:]):history[j].append((b,k))
        for i in range(2048):
            j=z[-1];b=actions[8192+i];k=step(j,8192+i,False,w=='changed' and i>=512 and affected[j] and reroute[i]);z.append(k)
            if i<1536:history[j].append((b,k))
        estimate=P.copy()
        for j,hist in enumerate(history):
            if any(not P[j,:,k].any() for b,k in hist[-12:]):
                u=2*P[j]
                for b,k in hist[-12:]:u[b,k]+=1
                estimate[j]=u/u.sum(1,keepdims=True)
        maps=a['learn'](estimate,'each');v=np.array(z[1536:]);acts=actions[9728:10240]
        def loss(triple):
            before,g,bit=triple
            b=np.arange(2)[None,:]^bit[:,None]
            p=a['prob'](a['pool'](a['compress'](estimate[np.arange(64)[:,None],b],before),g))
            q=p[g[v[:-1]],acts^bit[v[:-1]]]
            return (1+(q*q).sum(1)-2*q[np.arange(len(acts)),before[v[1:]]]).mean()
        trial=[];score=[];depth=6
        for d,(before,g,bit) in enumerate(maps):
            keep=(before,before,maps[d-1][2] if d else np.zeros(64,int))
            l,h=loss(keep),loss(maps[d]);score.append([l,h])
            if h>l+1e-12:depth=min(depth,d)
            trial.append(maps[:d]+[keep]*(6-d))
        trial.append(maps);best=plan(env,raw,goals,env)[1][-1];models=[]
        for t in trial:
            pi,values,steps=plan(estimate,t,goals,env);actual=evaluate(pi,env,goals)
            models.append(dict(regret=(best-actual).mean(),actions=sum(2*b[0] for b in steps),terms=sum(b[1] for b in steps),press=pi[-1,0],value=actual[0],steps=steps))
        out[w]=dict(stream=z,depth=depth,checks=min(6,depth+1),score=score,models=models,chosen=models[depth],reference=min(range(7),key=lambda d:models[d]['actions'] if models[d]['regret']<=models[0]['regret']+.005 else 9999))
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(7200,7220)],default=lambda x:x.tolist(),allow_nan=False))
