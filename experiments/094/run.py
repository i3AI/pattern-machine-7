from pathlib import Path
import numpy as np,json
def entropy(p):
    q=p.clip(1e-12,1-1e-12)
    return -q*np.log2(q)-(1-q)*np.log2(1-q)
def cluster(x,n):
    ids=np.arange(len(x));rows=(x+.5)/5;size=np.ones(len(x))
    while len(size)>n:
        a=rows@rows.T;d=a.diagonal()[:,None]+a.diagonal()[None,:]-2*a
        d[np.tril_indices(len(d))]=np.inf
        i,j=np.unravel_index(d.argmin(),d.shape)
        rows[i]=(rows[i]*size[i]+rows[j]*size[j])/(size[i]+size[j])
        size[i]+=size[j];ids[ids==j]=i;ids[ids>j]-=1
        rows=np.delete(rows,j,0);size=np.delete(size,j)
    total=np.zeros((n,16));np.add.at(total,ids,x)
    return (total+.5)/(4*size[:,None]+1),size/len(x),ids
def test(p,prior,truth,obs,order,mode,role):
    w=np.tile(prior,(len(obs),1));used=np.zeros_like(obs,bool);ix=np.arange(len(obs))
    steps=[];examples=[]
    for t in range(6):
        pred=w@p
        if t==5 or mode=='greedy':score=pred
        elif mode=='random':score=order
        elif mode=='entropy':score=entropy(pred)
        else:score=entropy(pred)-w@entropy(p)
        choose=np.where(used,-np.inf,score).argmax(1)
        assert not used[ix,choose].any()
        y=obs[ix,choose];chance=truth[ix,choose]
        steps.append(dict(success=chance.mean(),real=y.mean(),brier=((truth-pred)[~used]**2).mean(),
            special=(role[choose]>=8).mean(),best=np.where(used,0,truth).max(1).mean(),
            gain=(entropy(pred[ix,choose])-(w@entropy(p))[ix,choose]).mean()))
        examples.append([dict(p=pred[i].round(5).tolist(),button=int(choose[i]),actual=int(y[i]),chance=float(chance[i])) for i in range(4)])
        used[ix,choose]=True;w*=np.where(y[:,None],p[:,choose].T,1-p[:,choose].T);w/=w.sum(1,keepdims=True)
    return dict(steps=steps,examples=examples)
def run(seed):
    rng=np.random.default_rng(seed)
    while True:
        diag=np.stack([rng.permutation(np.arange(8)%2) for _ in range(8)],1)
        if len(np.unique(diag,axis=0))==8:break
    role=rng.permutation(16)
    profile=np.column_stack([.2+.6*diag,.02+.96*np.eye(8)])[:,role]
    labels=rng.permutation(np.arange(128)%8)
    train=rng.binomial(4,profile[labels])
    g,prior,ids=cluster(train,8)
    pool,pw,_=cluster(train,1)
    known=rng.integers(8,size=512);other=(known+rng.integers(1,8,size=512))%8
    roll=rng.random((512,16));order=rng.random((512,16))
    out=dict(seed=seed,purity=sum(np.bincount(labels[ids==i]).max() for i in range(8))/128,
             role=role.tolist(),groups=g.round(5).tolist(),prior=prior.tolist())
    for key,truth in [('known',profile[known]),('hybrid',np.where(role<8,profile[known],profile[other])),('random',np.full(roll.shape,.5))]:
        d={}
        for name,p,w in [('groups',g,prior),('episodes',(train+.5)/5,np.ones(128)/128),('pool',pool,pw)]:
            for mode in ['active','random','entropy','greedy']:
                d[name+'_'+mode]=test(p,w,truth,roll<truth,order,mode,role)
        out[key]=dict(models=d,truth=truth[:4].tolist())
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(1840,1860)]))
