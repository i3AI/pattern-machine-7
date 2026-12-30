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
    cmd=np.repeat([0,1],96)
    train,t,_,_=motion(np.tile(seen,(16,1)),0)
    perm=r.permutation(len(cmd));cmd=cmd[perm]
    train={k:v[perm] for k,v in train.items()}
    t={k:v[perm] for k,v in t.items()}
    loss={g:{k:0. for k in train} for g in t}
    for i,j in enumerate(cmd):
        ids=np.flatnonzero(cmd[:i]==j)
        for k,examples in train.items():
            if len(ids):w=near(examples[i:i+1],examples[ids])[0]
            for g in t:
                val=w@t[g][ids,j] if len(ids) else .5
                loss[g][k]+=float((val-t[g][i,j])**2)
    chosen={g:min(train,key=loss[g].get) for g in t}
    fixed=min(train,key=lambda k:sum(loss[g][k] for g in t))
    out=dict(seed=seed,held=held.tolist(),loss=loss,chosen=chosen,fixed=fixed)
    for name,ids,offset in [('normal',held,0),('shift',held,.3),('familiar',seen,0),('brightSeen',seen,.3)]:
        f,truth,frames,forecasts=motion(np.tile(ids,(64 if len(ids)==4 else 20,1)),offset)
        z=dict(frames=frames[:4].tolist(),lower=forecasts[:4].tolist())
        for goal,y in truth.items():
            pred={k:np.stack([near(f[k],train[k][cmd==j])@t[goal][cmd==j,j] for j in range(2)],1) for k in f}
            pred.update(selected=pred[chosen[goal]],fixed=pred[fixed])
            def choose(p):return np.where(p.max(1)>.5,p.argmax(1),2)
            target=choose(y);possible=target!=2
            assert np.array_equal(np.bincount(target)*4,np.array([1,1,2])*len(target))
            q=dict(target=target[:4].tolist(),truth=y[:4].tolist(),models={})
            for k,p in pred.items():
                c=choose(p)
                q['models'][k]=dict(error=((p-y)**2).mean(),success=(c==target).mean(),possible=(c[possible]==target[possible]).mean(),outputs=p[:4].tolist(),choice=c[:4].tolist())
            z[goal]=q
        out[name]=z
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(2160,2180)]))
