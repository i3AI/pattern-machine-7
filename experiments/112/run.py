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
    cmd=np.tile(np.repeat([0,1],96),3)
    train,t,_,_=motion(np.tile(seen,(48,1)),0)
    perm=np.concatenate([r.permutation(192)+192*i for i in range(3)])
    cmd=cmd[perm]
    train={k:v[perm] for k,v in train.items()}
    f,truth,frames,forecasts=motion(np.tile(held,(16,1)),.3)
    out=dict(seed=seed,frames=frames[:4].tolist(),lower=forecasts[:4].tolist())
    t['apart']=t['meet'][:,::-1];truth['apart']=truth['meet'][:,::-1]
    for case,final in [('returning','meet'),('novel','apart')]:
        goals=['meet','gate',final]
        y=np.array([t[goals[i//192]][p,cmd[i]] for i,p in enumerate(perm)])
        result=dict(steps=[],stream=[])
        keys=list(train);errors=[];longErrors=[];compare=[]
        def estimate(i,ids,probe,which):
            p=np.full((len(which),len(frames) if probe else 1,2),.5)
            for j in ([0,1] if probe else [cmd[i]]):
                sel=ids[cmd[ids]==j]
                if len(sel):
                    for h,k in enumerate(which):
                        p[h,:,j]=near(f[k] if probe else train[k][i:i+1],train[k][sel])@y[sel]
            return p
        for i,j in enumerate(cmd):
            g=goals[i//192]
            def best(e):return int(np.sum(e[-48:],axis=0).argmin()) if e else 0
            recent=best(errors);long=best(longErrors)
            if i==96:saved=recent
            past=np.sum(compare[-16:],axis=0) if compare else [0]*3
            recall=bool(past[1]<past[0]);choice=bool(past[2]<past[0])
            def infer(probe):
                p=estimate(i,np.arange(max(0,i-96),i),probe,keys)
                q=estimate(i,np.arange(max(0,i-192),i),probe,keys)
                frozen=estimate(i,np.arange(96),probe,[keys[saved]])[0] if i>=96 else p[recent]
                fixed=p[saved] if i>=96 else p[recent]
                pred=dict(recent=p[recent],long=q[long],always=frozen,locked=fixed,recall=frozen if recall else p[recent],choice=fixed if choice else p[recent])
                return p,q,pred
            if i%16==0:
                _,_,pred=infer(True)
                def choose(p):return np.where(p.max(1)>.5,p.argmax(1),2)
                target=choose(truth[g]);possible=target!=2
                z=dict(time=i,goal=g,recall=recall,choice=choice,recent=keys[recent],long=keys[long],saved=keys[saved] if i>=96 else None,target=target[:4].tolist(),truth=truth[g][:4].tolist(),models={})
                for k,p in pred.items():
                    c=choose(p)
                    z['models'][k]=dict(error=((p-truth[g])**2).mean(),success=(c==target).mean(),possible=(c[possible]==target[possible]).mean(),outputs=p[:4].tolist(),choice=c[:4].tolist())
                result['steps'].append(z)
            p,q,pred=infer(False)
            result['stream'].append(dict(cmd=int(j),y=y[i],recall=recall,choice=choice,pred={k:v[0,j] for k,v in pred.items()}))
            if i>=96:compare.append([(pred[k][0,j]-y[i])**2 for k in ['recent','always','locked']])
            errors.append((p[:,0,j]-y[i])**2);longErrors.append((q[:,0,j]-y[i])**2)
        for h,name in enumerate(['first','change','back']):
            a=result['steps'][h*12:h*12+12]
            result[name]={}
            for k in pred:
                acc=[z['models'][k]['success'] for z in a]
                result[name][k]=dict(late=float(np.mean(acc[6:])),start=float(np.mean(acc[:3])),delay=next((j*16 for j,v in enumerate(acc) if v>=.8),192),early=float(np.mean([(z['pred'][k]-z['y'])**2 for z in result['stream'][h*192:h*192+48]])))
        out[case]=result
    assert out['returning']['steps'][:24]==out['novel']['steps'][:24]
    assert out['returning']['stream'][:384]==out['novel']['stream'][:384]
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(2200,2220)]))
