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
def test(p,prior,truth,obs,final,order,mode,role,reuse):
    w=np.tile(prior,(len(obs),1));used=np.zeros_like(obs,bool);ix=np.arange(len(obs))
    steps=[];examples=[]
    for t in range(6):
        pred=w@p
        legal=np.ones_like(used) if reuse else ~used
        choice=np.where(legal,pred,-np.inf).argmax(1)
        if t==5:score=pred
        elif mode=='greedy':score=pred
        elif mode=='random':score=order
        elif mode=='entropy':score=entropy(pred)
        elif mode=='active':score=entropy(pred)-w@entropy(p)
        else:
            joint=(w@(p[:,:,None]*p[:,None,:]).reshape(len(p),-1)).reshape(len(w),16,16)
            valid=legal[:,None,:] & (reuse | ~np.eye(16,dtype=bool)[None,:,:])
            score=np.where(valid,joint,-np.inf).max(2)+np.where(valid,pred[:,None,:]-joint,-np.inf).max(2)
            for a in np.flatnonzero(~used[0]):
                value=0
                for like in [p[:,a],1-p[:,a]]:
                    post=w[0]*like
                    value+=post.sum()*((post/post.sum())@p)[valid[0,a]].max()
                assert abs(value-score[0,a])<1e-10
        choose=choice if t==5 else np.where(used,-np.inf,score).argmax(1)
        y=(final if t==5 else obs)[ix,choose]
        steps.append(dict(success=truth[ix,choice].mean(),real=final[ix,choice].mean(),
            brier=((truth-pred)[legal]**2).mean(),special=(role[choice]>=8).mean(),
            best=np.where(legal,truth,0).max(1).mean(),trialSpecial=(role[choose]>=8).mean()))
        examples.append([dict(p=pred[i].round(5).tolist(),button=int(choose[i]),actual=int(y[i]),chance=float(truth[i,choose[i]]),decision=int(choice[i])) for i in range(4)])
        if t<5:
            assert not used[ix,choose].any()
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
    fresh=rng.random(roll.shape)
    for key,truth in [('known',profile[known]),('hybrid',np.where(role<8,profile[known],profile[other])),('random',np.full(roll.shape,.5))]:
        d={}
        for reuse in [False,True]:
            for mode in ['value','active','random','entropy','greedy']:
                d[('reuse' if reuse else 'once')+'_'+mode]=test(g,prior,truth,roll<truth,fresh<truth,order,mode,role,reuse)
        out[key]=dict(models=d,truth=truth[:4].tolist())
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(1860,1880)]))
