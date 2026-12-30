import numpy as np,json
from pathlib import Path
def near(x,y):
    d=(x*x).sum(1)[:,None]+(y*y).sum(1)-2*x@y.T
    k=min(12,len(y));edge=np.partition(d,k-1,axis=1)[:,k-1,None]
    w=(d<edge).astype(float);w+=(d==edge)*(k-w.sum(1,keepdims=True))/(d==edge).sum(1,keepdims=True)
    return w/k
def run(seed):
    r=np.random.default_rng(seed);step=np.array([-11,1,11,-1]);eye=np.eye(4)
    def episode(n,offset=0):
        v=r.integers(4,size=n);turn=r.choice([-1,1],n)
        loc=np.stack([60-step[v]-step[(v-turn)%4],60-step[v],np.full(n,60)],1)
        x=r.uniform(offset,offset+.3,(n,3,121)).round(4)
        np.put_along_axis(x,loc[:,:,None],1,axis=2)
        return x.reshape(n,-1),np.stack([v,(v+turn)%4,(v-turn)%4],1)
    x,y=episode(512);action=r.integers(3,size=len(x));label=eye[y[np.arange(len(x)),action]]
    def features(a,b):
        pred=np.stack([near(a,x[action==i])@label[action==i] for i in range(3)],1)
        assert np.allclose(pred.sum(2),1)
        return dict(repeat=pred.reshape(len(a),12),straight=pred[:,0],direct=a,last=a[:,-121:],ideal=eye[b].reshape(len(a),12))
    from itertools import product
    # History index encodes current vertical direction and direction after +.
    pairs=np.array(list(product(range(4),repeat=2)))
    splits=[]
    for choices in product(range(4),repeat=4):
        ids=[np.flatnonzero((pairs[:,0]%2)*2+pairs[:,1]%2==j)[c] for j,c in enumerate(choices)]
        rest=np.delete(pairs,ids,0)
        if len(set(choices))==4 and all(len(set(rest[:,j]))==4 for j in range(2)):splits.append(ids)
    held=pairs[splits[r.integers(len(splits))]]
    seen=np.array([p for p in pairs if not (held==p).all(1).any()])
    assert len(seen)==12 and all(set(held[:,j])<=set(seen[:,j]) for j in range(2))
    def motion(ids,offset):
        h=ids.ravel();v=h//2*2;plus=h%2*2+1;minus=(plus+2)%4
        dirs=np.stack([v,plus,minus],1)
        loc=np.stack([60-step[v]-step[minus],60-step[v],np.full(len(v),60)],1)
        a=r.uniform(offset,offset+.3,(len(h),3,121)).round(4)
        np.put_along_axis(a,loc[:,:,None],1,axis=2)
        f=features(a.reshape(-1,363),dirs)
        peaks=a.argmax(2)
        prior=(np.diff(peaks,axis=1)[:,:,None]==step).argmax(2)
        f['track']=np.eye(4)[prior].reshape(len(h),8)
        physical=np.stack([(2*prior[:,1]-prior[:,0])%4,prior[:,0]],1)
        assert np.array_equal(physical,dirs[:,1:])
        f={k:m.reshape(len(ids),-1) for k,m in f.items() if k!='last'}
        def meet(d):
            end=np.array([0,4])[None,:,None]+2*step[d.reshape(-1,2,2)]
            return (end[:,0]==end[:,1]).astype(float)
        truth=meet(dirs[:,1:])
        assert np.all(truth.sum(1)<=1)
        prob=f['repeat'].reshape(-1,2,3,4)
        f['turns']=prob[:,:,1:].reshape(len(ids),16)
        f['plus']=prob[:,:,:2].reshape(len(ids),16)
        f['minus']=prob[:,:,[0,2]].reshape(len(ids),16)
        f['onlyPlus']=prob[:,:,1].reshape(len(ids),8)
        f['onlyMinus']=prob[:,:,2].reshape(len(ids),8)
        f={k:f[k] for k in ['straight','onlyPlus','onlyMinus','plus','minus','turns','repeat']}
        def meet(d):
            end=np.array([0,4])[None,:,None]+2*step[d.reshape(-1,2,2)]
            return (end[:,0]==end[:,1]).astype(float)
        vert=v.reshape(-1,2)
        gates=np.stack([(vert==[0,2]).all(1),(vert==[2,0]).all(1)],1).astype(float)
        return f,dict(meet=meet(dirs[:,1:]),gate=gates),a.reshape(-1,2,363),prob
    goals=['meet','gate'];r.shuffle(goals)
    lengths=[int(r.integers(64,97)),*r.integers(176,225,2).tolist()]
    phase=np.repeat(['noise',*goals],lengths);n=len(phase)
    cmd=r.integers(2,size=n)
    train,t,_,_=motion(seen[r.integers(len(seen),size=n)],0)
    t['noise']=r.integers(2,size=(n,2))
    y=np.array([t[p][i,j] for i,(p,j) in enumerate(zip(phase,cmd))])
    f,truth,frames,forecasts=motion(np.tile(held,(16,1)),.3)
    errors=[];keys=list(train);archive=[];random=None
    def predict(k,ids,v,j):
        ix=ids[cmd[ids]==j]
        return near(v,train[k][ix])@y[ix] if len(ix) else np.full(len(v),.5)
    def choose(p):return np.where(p.max(1)>.5,p.argmax(1),2)
    def snapshot(i):
        ids=np.arange(i-96,i);k=keys[np.sum(errors[-48:],axis=0).argmin()]
        p=np.stack([predict(k,ids,f[k],j) for j in range(2)],1)
        c=choose(p)
        z=dict(time=i,key=k,composition={g:int((phase[ids]==g).sum()) for g in ['noise','meet','gate']},outputs=p[:4].tolist(),choice=c[:4].tolist())
        for g in goals:z[g]=float((c==choose(truth[g])).mean())
        z['better']=max(z[g] for g in goals);z['mean']=(z['meet']+z['gate'])/2
        return z
    pending=None;best=None
    for i,j in enumerate(cmd):
        ids=np.arange(max(0,i-96),i)
        if i>=96 and i%48==0:
            pending=snapshot(i);loss=[]
        if pending is not None:
            k=pending['key'];u=pending['time']
            value=predict(k,np.arange(u-96,u),train[k][i:i+1],j)[0]
            loss.append(float((value-y[i])**2))
            if len(loss)==32:
                pending['validation']=float(np.mean(loss))
                archive.append(pending);m=len(archive)-1
                if best is None or archive[best]['validation']>pending['validation']:best=m
                if r.integers(m+1)==0:random=m
                pending=None
        errors.append(np.array([(predict(k,ids,train[k][i:i+1],j)[0]-y[i])**2 for k in keys]))
    selected=dict(best=best,first=0,last=len(archive)-1,random=random,recent=len(archive))
    assert best==np.argmin([v['validation'] for v in archive])
    oracle={g:max(range(len(archive)),key=lambda i:archive[i][g]) for g in goals}
    archive.append(snapshot(n))
    return dict(seed=seed,lengths=lengths,goals=goals,frames=frames[:4].tolist(),lower=forecasts[:4].tolist(),truth={g:truth[g][:4].tolist() for g in goals},archive=archive,selected=selected,oracle=oracle,models={k:{f:archive[i][f] for f in ['meet','gate','better','mean']} for k,i in selected.items()})
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(2220,2240)]))
