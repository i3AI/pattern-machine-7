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
    z=[x[-1]];history=[[] for _ in range(64)]
    for j,b,k in zip(x[:-1],actions,x[1:]):history[j].append((b,k))
    history=[l[-12:] for l in history];snaps=[]
    for i in range(4609):
        changed=512<=i<2560;env=altered if changed else true
        if i in [1024,1536,3584]:
            estimate=P.copy();flag=np.zeros(64,bool)
            for j,hist in enumerate(history):
                if any(not P[j,:,k].any() for b,k in hist):
                    flag[j]=True;u=2*P[j]
                    for b,k in hist:u[b,k]+=1
                    estimate[j]=u/u.sum(1,keepdims=True)
            rebuilt=a['learn'](estimate,'each');priv=a['learn'](env,'each')
            settings=dict(ee=(estimate,rebuilt),te=(estimate,priv),et=(env,rebuilt),tt=(env,priv),flat=(estimate,raw),oracle=(env,raw))
            plans={k:plan(model,maps,goals,env) for k,(model,maps) in settings.items()}
            best=plans['oracle'][1][-1];models={}
            for k,(pi,v,steps) in plans.items():
                c0,maps=settings[k];before,g,bit=maps[0]
                b=np.arange(2)[None,:]^bit[:,None]
                pooled=a['prob'](a['pool'](c0[np.arange(64)[:,None],b],g))
                pred=pooled[g[:,None],b]
                tv=np.abs(pred-env).sum(2)/2
                actual=evaluate(pi,env,goals);loss=best-actual
                models[k]=dict(regret=loss.mean(),affected=loss[:,affected].mean(),other=loss[:,~affected].mean(),press=pi[-1,0],value=actual[0],steps=steps,actions=sum(2*t[0] for t in steps),terms=sum(t[1] for t in steps),tv=tv.mean(),individual=tv,maps=[g for _,g,_ in maps],swaps=[b for _,_,b in maps])
            snaps.append(dict(t=i,flag=flag.copy(),models=models))
        if i==4608:break
        j=z[-1];b=actions[8192+i];k=step(j,8192+i,False,changed and affected[j] and reroute[i]);z.append(k)
        history[j]=(history[j]+[(b,k)])[-12:]
    return dict(seed=seed,train=x,actions=actions,affected=affected,goal=goals[0],stream=z,snap=snaps)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(7100,7120)],default=lambda x:x.tolist(),allow_nan=False))
