from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
base=runpy.run_path(str(here.parent/'134/run.py'))
def fit(x,y,q):
    m=x.shape[1];odds=np.zeros((m,int(max(q.max(),x.max()))+1));loss=np.zeros(m);ids=np.arange(m)
    for row,val in zip(x,y):
        a=odds[ids,row];p=1/(1+np.exp(-np.clip(a,-500,500)))
        loss+=np.log(.15+.7*(p if val else 1-p))
        odds[ids,row]+=(2*int(val)-1)*np.log(.85/.15)
    w=np.exp(loss-loss.max());w/=w.sum()
    return (1/(1+np.exp(-np.clip(odds[ids,q],-500,500))))@w,w
def run(seed):
    b=base['run'](seed);t=b['classes'];g=b['code'][0];u=b['labels']['repeat']
    r=np.random.default_rng(seed+5000);pos=int(r.integers(3));responsive=np.array([r.choice(np.where(t==i)[0]) for i in range(2)])
    alias=np.array([np.where(t==k)[0] for k in range(2)])
    X=np.indices((16,16,16)).reshape(3,-1).T;wt=np.array([256,16,1])
    seen=np.unique(np.concatenate([base['triple'](f)@wt for f in b['frames'][:-1]]))
    tr=r.choice(seen,512,replace=False);test=np.setdiff1d(np.arange(4096),seen);assert len(test)==b['size']
    a,c,d=t[X].T;true=a^(c&d);active=np.isin(X[:,pos],responsive)
    bits=g[X]@[4,2,1];labels=u[bits];color=np.array([np.array(b['outputs']['repeat'])[np.where(b['labels']['repeat'][b['inputs']['repeat']]==i)[0][0]] for i in [0,1]])
    pref=(color[:,g==1].sum(1)>.5).astype(int)[labels]
    action=r.integers(2,size=len(tr));nextkey=alias[true[tr]^(action&active[tr])^(r.random(len(tr))<.15),r.integers(8,size=len(tr))]
    train=tr[action==1];diff=g[nextkey[action==1]]^pref[train]
    forecasts={};weights={}
    for k,H in dict(group=labels[:,None],bits=bits[:,None],patch=np.arange(4096)[:,None],color=X,center=X[:,1:2],known=X[:,pos:pos+1]).items():
        p,w=fit(H[train],diff,H[test]);weights[k]=w
        forecasts[k]=np.column_stack([pref[test],np.where(pref[test],1-p,p)])
    def actioninputs(x,act):return X[x]+16*np.asarray(act).reshape(-1,1)
    p,w=fit(actioninputs(tr,action),g[nextkey],np.vstack([X[test],X[test]+16]))
    weights['direct']=w;forecasts['direct']=p.reshape(2,-1).T
    actual=np.column_stack([true[test],true[test]^active[test]])
    forecasts['never']=np.column_stack([pref[test],pref[test]])
    forecasts['perfect']=actual
    goal=np.array([0,1])[None,:,None];utility=np.where(goal==1,.15+.7*actual[:,None,:],.85-.7*actual[:,None,:])-[0,.15]
    ideal=utility.argmax(2).astype(bool);assert ideal.sum()==active[test].sum()
    ix=np.concatenate([r.choice(np.where(active[test]==v)[0],12,replace=False) for v in [1,0]])
    models={}
    for k,p in forecasts.items():
        guess=np.where(goal==1,.15+.7*p[:,None,:],.85-.7*p[:,None,:])-[0,.15]
        choose=guess.argmax(2);reward=np.take_along_axis(utility,choose[:,:,None],2).mean()
        models[k]=dict(reward=reward,regret=utility.max(2).mean()-reward,take=choose[ideal].mean(),waste=choose[~ideal].mean(),choices=choose[ix],chance=.15+.7*p[ix],weights=weights.get(k))
    return dict(seed=seed,pos=pos,responsive=responsive,classes=t,code=g,upper=u,distribution=color,size=len(test),rate=ideal.mean(),correct=(t==g).mean(),preferred=(pref[test]==true[test]).mean(),keys=X[test[ix]],training=X[tr[:12]],actions=action[:12],observed=nextkey[:12],actual=actual[ix],targets=alias[:,0],models=models)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(3700,3720)],default=lambda a:a.tolist()))
