from pathlib import Path
import numpy as np,json
P=np.array([[0,0,1,1],[0,1,0,1],[0,1,1,0],[0,1,2,3]])
def ix(x,a,n):
    return ((a[:,None]*n+np.roll(x,1,1))*n+x)*n+np.roll(x,-1,1)
def rule(rng):
    while True:
        t=rng.permutation([0,0,0,0,1,1,1,1])
        if all((t!=t[np.arange(8)^j]).any() for j in [1,2,4]):return t
def world(seed,positive):
    rng=np.random.default_rng(seed+10000*(not positive))
    g=seed%3
    G=P[g]
    render=np.stack([np.where(G==j)[0] for j in [0,1]])
    t=rule(rng)
    u=rule(rng)
    while np.array_equal(t,u):u=rule(rng)
    rulebook=np.r_[t,u] if positive else rng.integers(4,size=128)
    def paint(z):return render[z,rng.integers(2,size=z.shape)]
    def step(x,a):
        return paint(rulebook[ix(G[x],a,2)]) if positive else rulebook[ix(x,a,4)]
    exclude=np.zeros(128,bool)
    exclude[rng.choice(128,16,replace=False)]=True
    def dataset(train,size):
        X=[];A=[]
        while sum(map(len,X))<size:
            x=rng.integers(4,size=(4096,12))
            a=rng.integers(2,size=(4096,4))
            bad=exclude[ix(x,a[:,0],4)]
            keep=~bad.any(1) if train else bad[:,0]
            X.append(x[keep]);A.append(a[keep])
        return np.concatenate(X)[:size],np.concatenate(A)[:size]
    x,a=dataset(True,256)
    y=step(x,a[:,0])
    tables=[]
    errors=[]
    for p in P:
        n=p.max()+1
        ids=ix(p[x],a[:,0],n)
        counts=np.zeros((2*n**3,n))
        loss=[]
        for i,target in zip(ids,p[y]):
            freq=counts[i]+.5
            q=freq/freq.sum(1,keepdims=True)
            loss.append(((q-np.eye(n)[target])**2).sum(1).mean()/2)
            np.add.at(counts,(i,target),1)
        tables.append(counts)
        errors.append([np.mean(loss),np.mean(loss[-64:])])
    chosen=int(np.argmin(np.array(errors)[:3,0]))
    accept=bool(errors[chosen][1]<=.02)
    cal=rng.integers(4,size=64)
    test,act=dataset(False,512)
    alt=paint(G[test])
    flip=test.copy()
    loc=rng.integers(12,size=512)
    flip[np.arange(512),loc]=paint(1-G[test[np.arange(512),loc]])
    inputs=np.stack([test,alt,flip])
    real=inputs
    for j in range(4):
        real=np.stack([step(v,act[:,j]) for v in real])
        if not j:first=real[0]
    decisive=G[real[0,:,0]]!=G[real[2,:,0]]
    assert decisive.any()
    demo=np.array([0,1,2,3,decisive.argmax()])
    out=dict(hidden=g,selected=chosen,accept=accept,loss=errors,coverage=[int((v.sum(1)>0).sum()) for v in tables],
             decisive=int(decisive.sum()),inputs=inputs[:,demo].tolist(),actions=act[demo].tolist(),actual=real[:,demo].tolist(),
             first=first[demo].tolist(),models=[])
    coins=rng.random((4,32,512,12))
    for k in range(5):
        p=P[min(k,3)]
        n=p.max()+1
        c=tables[min(k,3)]
        read=np.zeros((n,2))
        np.add.at(read,(p[cal],G[cal]),1)
        read=read.argmax(1)
        mode=c.argmax(1)
        freq=np.divide(c,c.sum(1,keepdims=True),out=np.full_like(c,1/n),where=c.sum(1,keepdims=True)>0)
        cdf=freq.cumsum(1)[:,:-1]
        forecasts=[]
        for z in inputs:
            state=np.broadcast_to(p[z],(32 if k==4 else 1,512,12))
            for j in range(4):
                ids=ix(state.reshape(-1,12),np.tile(act[:,j],len(state)),n).reshape(state.shape)
                state=(coins[j,...,None]>cdf[ids]).sum(3) if k==4 else mode[ids]
                q=read[state].mean(0)
                if j==0 and not forecasts:early=q
            forecasts.append(q)
        probs=np.stack(forecasts)
        pred=(probs>.5).astype(int)
        correct=pred[0]==G[real[0]]
        out['models'].append(dict(read=read.tolist(),one=((early[:,0]>.5)==G[first[:,0]]).mean(),acc=correct[:,0].mean(),
            cell=correct.mean(),exact=correct.all(1).mean(),split=(pred[0]!=pred[1]).any(1).mean(),
            detect=(pred[0,decisive,0]!=pred[2,decisive,0]).mean(),examples=probs[:,demo].tolist(),early=early[demo].tolist()))
    out['models'].append(out['models'][chosen])
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([dict(seed=i,yes=world(i,True),no=world(i,False)) for i in range(820,840)]))
