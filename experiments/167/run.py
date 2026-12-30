from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
a=runpy.run_path(str(here.parent/'165/run.py'))
def plan(c,maps,goals):
    v=goals;policy=[];size=0
    for before,g,bit in maps:
        p=a['prob'](a['pool'](a['compress'](c[np.arange(64)[:,None],np.arange(2)[None,:]^bit[:,None]],before),g))
        q=(v@p.reshape(-1,v.shape[1]).T).reshape(len(v),-1,2);v=q.max(2)
        policy.append(q.argmax(2)[:,g]^bit);size+=2*len(p)
    return np.array(policy),v,size
def evaluate(policy,true,goals):
    v=goals
    for b in policy:
        q=(v@true.reshape(-1,64).T).reshape(len(v),64,2);v=np.take_along_axis(q,b[:,:,None],axis=2)[:,:,0]
    return v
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
    small,_,smallsize=plan(c,each,goals);flat,_,_=plan(c,raw,goals)
    out=dict(seed=seed,train=x,actions=actions,affected=affected,goals=goals[:2],size=smallsize,groups=[len(np.unique(g)) for _,g,_ in each])
    for w in ['swap','route']:
        altered=true.copy()
        if w=='swap':altered[affected]=true[affected,::-1]
        else:altered[affected]=.5*(true[affected]+true[affected][:,:,p[inv^2]])
        z=[x[-1]];belief=np.zeros(64);flag=np.zeros(64,bool);life=c.copy();recent=np.zeros_like(c);history=[[] for _ in range(64)]
        for j,b,k in zip(x[:-1],actions,x[1:]):history[j].append((b,k))
        for j in range(64):
            history[j]=history[j][-12:]
            for b,k in history[j]:recent[j,b,k]+=1
        logs=[];snap=[]
        for i in range(4609):
            changed=512<=i<2560;env=altered if changed else true
            if i in [0,512,768,1024,1536,2560,2816,3072,3584,4608]:
                oracle,best,_=plan(env,raw,goals);orient=belief>.5
                policies=dict(frozen=small,local=small^orient,flat=flat^orient,perfect=small^(affected&(changed and w=='swap')),lifetime=plan(life,raw,goals)[0],recent=plan(np.where(recent.sum(2,keepdims=True)>0,recent,c),raw,goals)[0],oracle=oracle)
                models={}
                for k,pi in policies.items():
                    actual=evaluate(pi,env,goals);loss=best-actual
                    models[k]=dict(regret=loss.mean(),affected=loss[:,affected].mean(),other=loss[:,~affected].mean(),press=pi[-1,:2],value=actual[:2])
                snap.append(dict(t=i,belief=belief.copy(),flag=flag.copy(),hits=flag[affected].mean(),false=flag[~affected].mean(),models=models))
            if i==4608:break
            j=z[-1];b=actions[8192+i];active=changed and affected[j]
            k=step(j,8192+i,active and w=='swap',active and w=='route' and reroute[i]);z.append(k)
            prior=.002+.996*belief[j];normal,reverse=.99*P[j,[b,1-b],k]+.01/64
            prob=(1-prior)*normal+prior*reverse
            def chance(arr):
                n=arr[j,b].sum()
                return .99*(arr[j,b,k]/n if n else P[j,b,k])+.01/64
            logs.append(-np.log([normal,prob,chance(life),chance(recent),.99*env[j,b,k]+.01/64]))
            belief[j]=prior*reverse/prob;flag[j]|=not P[j,:,k].any()
            life[j,b,k]+=1;recent[j,b,k]+=1;history[j].append((b,k))
            old,dest=history[j].pop(0);recent[j,old,dest]-=1
        out[w]=dict(stream=z,snap=snap,loss=[np.mean(logs[l:h],0) for l,h in [(0,512),(512,2560),(2560,4608)]])
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(6900,6920)],default=lambda x:x.tolist(),allow_nan=False))
