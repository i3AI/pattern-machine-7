from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'134/run.py'))
alg=runpy.run_path(str(here.parent/'123/run.py'))
groups,pool,prob=[alg[k] for k in ('groups','pool','prob')]
def run(seed):
    b=base['run'](seed);t=b['classes'];g=b['code'][0];u=b['labels']['repeat']
    r=np.random.default_rng(seed+5000);alias=np.array([np.where(t==k)[0] for k in range(2)])
    h=np.zeros(16,int)
    for row in alias:h[row]=r.permutation([0,1]*4)
    X=np.indices((16,16,16)).reshape(3,-1).T;left,center,right=X.T
    order=r.permutation(16);hold=np.isin((order[right]-order[left])%16,r.choice(np.arange(1,16),4,replace=False))
    tr=r.choice(np.flatnonzero(~hold),1024);test=np.flatnonzero(hold);assert len(test)==1024
    a,c,d=t[X].T;true=a^(c&d);active=h[left]^h[right]
    bits=g[X]@[4,2,1];labels=u[bits];color=np.array([b['outputs']['repeat'][np.where(u[b['inputs']['repeat']]==i)[0][0]] for i in [0,1]])
    pref=(color[:,g==1].sum(1)>.5).astype(int)[labels]
    action=r.integers(2,size=len(tr));nxt=alias[true[tr]^(action&active[tr])^(r.random(len(tr))<.15),r.integers(8,size=len(tr))]
    train=tr[action==1];pulsed=g[nxt[action==1]];diff=pulsed^pref[train]
    S,N,A=np.zeros((3,16,16));ij=(left[train],right[train])
    for C,v in [(N,1),(S,2*diff-1),(A,2*pulsed-1)]:np.add.at(C,ij,v)
    i,j=left[test],right[test];assert not N[i,j].any()
    w,v=np.linalg.eigh(S+S.T);simple=(v[:,abs(w).argmax()]>0).astype(int)
    gs=dict(group=groups(S,N),given=h,passive=g,raw=groups(A,N),simple=simple)
    P={k:prob(pool(A if k=='raw' else S,z,z))[z[i],z[j]] for k,z in gs.items()}
    P.update(table=prob(S[i,j]),individual=(prob(S.sum(1)[i])+prob(S.sum(0)[j]))/2,never=np.zeros(len(i)))
    actual=np.column_stack([true[test],true[test]^active[test]])
    goal=np.array([0,1])[None,:,None]
    def utility(x):return np.where(goal==1,.15+.7*x[:,None,:],.85-.7*x[:,None,:])-[0,.15]
    ideal=utility(actual).argmax(2).astype(bool);ix=r.choice(len(i),32,replace=False)
    models={}
    for k,p in P.items():
        z=pref[test];f=np.column_stack([z,p if k=='raw' else np.where(z,1-p,p)])
        choices=utility(f).argmax(2);reward=np.take_along_axis(utility(actual),choices[:,:,None],2).mean()
        models[k]=dict(reward=reward,regret=utility(actual).max(2).mean()-reward,take=choices[ideal].mean(),waste=choices[~ideal].mean(),choices=choices[ix],chance=.15+.7*f[ix],code=gs.get(k),agreement=max((gs[k]==h).mean(),(gs[k]!=h).mean()) if k in gs else None)
    return dict(seed=seed,classes=t,code=g,upper=u,distribution=color,rate=ideal.mean(),correct=(t==g).mean(),preferred=(pref[test]==true[test]).mean(),keys=X[test[ix]],training=X[tr[:12]],actions=action[:12],observed=nxt[:12],actual=actual[ix],targets=alias[:,0],models=models,optimal=ideal[ix].astype(int),pulses=len(train))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(3800,3820)],default=lambda a:a.tolist()))
