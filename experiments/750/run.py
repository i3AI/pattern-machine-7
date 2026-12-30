import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
import base64,zlib
def stream(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    r=np.random.default_rng([750,k]);idx=r.permutation(3072)[:312]
    images=pix[k,idx].reshape(-1,196)/255
    labels=np.array(data['labels'][k])[idx]
    visible=np.stack([r.permutation(196)[:128] for _ in range(216)])
    order=np.stack([r.permutation(196) for _ in range(96)])
    return images,labels,visible,order,idx,r
from pm7.integrated.r750.unit import prepare,query
def purity(tags,ids):
    i,j=np.triu_indices(len(tags),1);g=tags[i]==tags[j]
    return float((ids[i][g]==ids[j][g]).mean())
def run(k):
    images,labels,visible,order,idx,r=stream(k);ids=labels[24:216]
    assert np.array_equal(np.unique(ids),np.arange(10))
    state=prepare(k,images[:216],visible);g=state[4];shuffle=r.permutation(g)
    P=[];cases=[None,None];worst=-1;loss=[];menus=[]
    for j,(x,q,f) in enumerate(zip(images[216:],order,labels[216:])):
        v=q[:16];hidden=q[16:]
        p,w=query(state,shuffle,ids,x[v],v,f);P.append(p)
        mse=((p[:,hidden]-x[hidden])**2).mean(1)
        m=hidden[:176].reshape(22,8);pick=p[:,m].argmax(2)
        reg=x[m].max(1)-x[m[np.arange(22),pick]]
        loss.append([mse,reg.mean(1)]);menus.append(reg)
        if j==0 or mse[0]>worst:
            ex=dict(j=j,x=x,p=p,q=q,w=w,label=int(f))
            if j==0:cases[0]=ex
            if mse[0]>worst:cases[1]=ex;worst=mse[0]
    for name,a in [('pred',P),('menu',menus),('mask',order),('visible',visible)]:
        np.save(here/f'{name}{k}.npy',np.stack(a))
    scores=np.stack(loss);cost=scores.mean(0)
    return dict(k=k,data=cases,cost=cost,win=cost[:,0]<cost[:,1],tag=g,shuffled=shuffle,ids=ids,idx=idx,labels=labels,purity=[purity(b,ids) for b in [g,shuffle]]),scores
def stats(a):
    idx=np.random.default_rng([750,1]).integers(0,12,(50000,12))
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
