import json,numpy as np
from pathlib import Path
from itertools import combinations
goals=np.array(list(combinations(range(8),2)))
G=np.eye(8)[goals].sum(1)
def counts(X,A,Y,alpha):
    n=len(X);z=(X[:,:,None]==np.arange(2)).reshape(n,20).astype(float)
    C=np.stack([z.T@(z*(A*8+Y==i)[:,None]) for i in range(24)],axis=-1).reshape(10,2,10,2,3,8)
    w=C.sum((-1,-2))/n
    assert np.allclose(w.sum((1,3)),1)
    def dist(c):
        h=c+alpha;s=h.sum(-1,keepdims=True)
        return np.divide(h,s,out=np.full_like(h,1/8),where=s>0)
    return w,dist(C),dist(C.sum(3)[:,:,0])
def policies(data,X,Y,exact=False):
    w,p,s=data
    # goal, first test, answer, second test, answer, button
    v=np.einsum('ijKlab,gb->gijKla',p,G)
    V=(v.max(-1)*w).sum(-1)
    mask=np.eye(10,dtype=bool)[:,None,:]
    def optimize(score):
        score=np.where(mask,-np.inf,score)
        return score.max(-1).sum(-1).argmax(1),score.argmax(-1)
    root,branch=optimize(V)
    fixed=(np.where(mask,-np.inf,V).sum(2)).reshape(len(G),-1).argmax(1)
    greedy=(np.einsum('ijab,gb->gija',s,G).max(-1)*w.sum(3)[:,:,0]).sum(2).argmax(1)
    general=optimize(np.broadcast_to(((p*np.log2(np.maximum(p,1e-30))).sum(-1).mean(-1)*w).sum(-1),V.shape))
    out={};g=np.arange(len(G));ids=np.arange(len(X))
    for name,i,branches in [('plan',root,branch),('fixed',fixed//10,np.broadcast_to((fixed%10)[:,None,None],branch.shape)),('greedy',greedy,branch),('general',*general)]:
        b=branches[g,i];j=b[g[:,None],X[:,i].T]
        val=v[g[:,None],i[:,None],X[:,i].T,j,X[ids,j]]
        button=val.argmax(-1);success=G[g[:,None],Y[ids,button]]
        out[name]=dict(score=success.mean(),different=(b[:,0]!=b[:,1]).mean(),roots=len(set(i.tolist())),first=i,second=b,buttons=button,prob=val,bygoal=success.mean(1))
    if not exact:
        sample=[];means=[]
        for i in range(10):
            for j in range(10):
                if i==j:continue
                val=v[:,i,X[:,i],j,X[:,j],:]
                if val.shape!=(28,32,3):val=val.transpose(1,0,2)
                a=val.argmax(-1);means.append(G[g[:,None],Y[ids,a]].mean(1))
                if not sample:sample=[val,a]
        out['random']=dict(score=np.mean(means),bygoal=np.mean(means,axis=0),prob=sample[0],buttons=sample[1])
    return out
def run(seed):
    rng=np.random.default_rng(seed)
    X=np.array([rng.permutation(32)%2 for _ in range(10)]).T
    Y=np.array([rng.permutation(8)[:3] for _ in range(32)])
    t=rng.integers(32,size=8192);a=rng.integers(3,size=len(t))
    data=counts(X[t],a,Y[t,a],.5);M=policies(data,X,Y)
    O=policies(counts(X.repeat(3,0),np.tile(np.arange(3),32),Y.ravel(),0),X,Y,True)
    for k in ['plan','fixed','greedy']:M['oracle' if k=='plan' else 'true'+k]=O[k]
    for k,d in M.items():
        assert np.array_equal(d['prob'].argmax(-1),d['buttons'])
        assert np.all(M['oracle']['bygoal']>=d['bygoal']-1e-9)
        if k!='random':assert not np.any(d['first'][:,None]==d['second'])
    return dict(seed=seed,goals=goals,X=X,Y=Y,models=M)
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(12800,12820)],default=lambda x:x.tolist(),allow_nan=False))
