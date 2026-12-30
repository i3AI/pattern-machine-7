import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r773.unit import Unit,read
names=['Neighbor','Variance','Random','Global','Raw']
def source(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    idx=np.random.default_rng([773,k]).permutation(3072)
    return np.pad(pix[k,idx]/255,((0,0),(1,1),(1,1))),np.array(data['labels'])[k,idx],np.array(data['indices'])[k,idx]
def run(k):
    x,y,ids=source(k);models=[Unit(k,s) for s in names]
    r=np.random.default_rng([773,k,1]);bank=[];history=[]
    for t in range(2048):
        if t<512:bank.append(t)
        else:
            i=r.integers(t+1)
            if i<512:bank[i]=t
        if t%128==127:
            for b in models:b.train(x[bank])
            history.append(np.array(bank))
    for j,L in enumerate(history):np.save(here/f'bank{j}_{k}.npy',L)
    X=x[2048:];Y=y[2048:];C=[];P=[]
    for j,b in enumerate(models):
        F=b.encode(X);T=b.encode(X[:,:8]);C.append([]);P.append([])
        for key,v in [('full',F),('top',T)]:np.save(here/f'{key}{j}_{k}.npy',v)
        for n in [256,32]:
            C[-1].append(read(F,np.eye(10)[Y],n))
            P[-1].append(read(T,X[:,8:].reshape(len(X),128),n).clip(0,1))
    C=np.array(C).transpose(1,2,0,3);P=np.array(P).transpose(1,2,0,3)
    for key,v in [('ids',ids),('label',C),('ink',P)]:np.save(here/f'{key}{k}.npy',v)
    data=[];scores=[]
    for j in range(2):
        for h,e in enumerate([C[j].argmax(2)!=Y[256:,None],((P[j]-X[256:,None,8:].reshape(768,1,128))**2).mean(2)]):
            scores.append(e.mean(0))
            def ex(i):return dict(i=int(i),x=X[i+256],true=int(Y[i+256]),pred=C[j,i],ink=P[j,i])
            data.append([ex(0),ex(e[:,0].argmax())])
    cost=np.stack(scores)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([773,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
