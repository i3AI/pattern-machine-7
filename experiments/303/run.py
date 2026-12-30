from pathlib import Path
import numpy as np,sys,json,copy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.switch_v1 import Switch,Unit
names=['dense+','dense-','sparse+','sparse-']
def stream(seed):
    rng=np.random.default_rng(seed)
    segments=[];meta=[]
    for group in range(100):
        for k in rng.permutation(3 if group<80 else 4):
            length=rng.integers(16,49)
            x=np.zeros(8)
            if k<2:x=rng.uniform(-.8,.8,8)
            else:x[rng.choice(8,2,replace=False)]=[.8,-.8]
            idx=(np.arange(8)-np.arange(length)[:,None]*(1-2*(k%2)))%8
            segments.append((x[idx]+rng.normal(0,.03,idx.shape)).clip(-1,1))
            meta.extend((k,t,group) for t in range(length))
    return np.concatenate(segments),np.array(meta)
def run():
    seeds=range(30300,30320);n=len(seeds)
    data=[stream(s) for s in seeds]
    T=max(len(x) for x,_ in data)
    z=np.zeros((T,n,8));labels=np.full((T,n,3),-1)
    for i,(x,m) in enumerate(data):z[:len(x),i]=x;labels[:len(x),i]=m
    k,t,g=labels.transpose(2,0,1)
    rand=np.stack([np.random.default_rng([s,303,1]).integers(2,size=T) for s in seeds],axis=1)
    net,random,oracle=[Switch(seeds) for _ in range(3)]
    assert np.all(np.any(net.units.weights[::2]!=net.units.weights[1::2],axis=(1,2)))
    single=Unit(n,8)
    forecasts=np.empty((T,n,4,8));belief=np.empty((T,n,2));parts=np.empty((T,n,2,8))
    ix=np.arange(n)
    def predict(h):
        return np.stack(((h.predict()*h.prob[:,:,None]).sum(1),single.forecast,random.predict()[ix,rand[i]],oracle.predict()[ix,k[i]%2]),axis=1)
    for i,v in enumerate(z):
        train=(g[i]>=0)&(g[i]<80)
        forecasts[i]=predict(net);belief[i]=net.prob;parts[i]=net.predict()
        if i==500:
            twin=copy.deepcopy(net)
            before=predict(twin)
            twin.observe(-v,train)
            assert np.array_equal(before,forecasts[i]) and np.array_equal(predict(net),before)
        net.observe(v,train)
        random.observe(v,train,rand[i])
        oracle.observe(v,train,k[i]%2)
        single.step(v,v,train)
    loss=((forecasts-z[:,:,None])**2).mean(-1)
    rows=[]
    for j,s in enumerate(seeds):
        K,H,G=labels[:,j].T
        train=(G>=0)&(G<80);test=G>=80
        assert np.array_equal(np.bincount(K[train&(H==0)],minlength=4),[80,80,80,0])
        assert np.array_equal(np.bincount(K[test&(H==0)]),[20]*4)
        pred=belief[:,j].argmax(1)
        same=pred==K%2
        flip=same[train&(H>=4)&(K<2)].mean()<.5
        first=loss[(G==80)&(K==3)&(H>=4),j].mean(0)
        row=dict(seed=s,flip=flip,first=first,passes=first[0]<=.5*first[1],identity=True)
        for a,name in enumerate(names):
            mask=test&(K==a)
            late=mask&(H>=4)
            l=loss[late,j].mean(0)
            agreement=(same[late]!=flip).mean()
            row['passes'] &= agreement>=.9 and l[0]<=min(.5*l[1],.5*l[2],2*l[3]+.002)
            row['identity'] &= l[3]<=.5*l[1]
            examples=[]
            for b in [1,4,10]:
                u=np.flatnonzero(mask&(H==b))[0]
                examples.append(dict(tick=u,input=z[u-2:u,j],pred=forecasts[u,j],target=z[u,j],prob=belief[u,j],parts=parts[u,j]))
            row[name]=dict(late=l,early=loss[mask&(H<4),j].mean(0),agreement=agreement,examples=examples)
        rows.append(row)
    return rows
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps(run(),default=lambda x:x.tolist(),allow_nan=False))
