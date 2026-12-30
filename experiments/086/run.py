import numpy as np,json
from pathlib import Path
N=32
def fit(ids,y):
    i,j=ids.T
    a=np.zeros((N,N));np.add.at(a,(i,j),2*y-1)
    a=a+a.T-np.diag(a.diagonal())
    val,vec=np.linalg.eigh(a);k=abs(val).argmax();v=vec[:,k]
    z=(v>=0).astype(int);pair=z[i]+z[j]
    p=(np.bincount(pair,weights=y,minlength=3)+.5)/(np.bincount(pair,minlength=3)+1)
    count=np.zeros_like(a);np.add.at(count,(i,j),1)
    count=count+count.T-np.diag(count.diagonal())
    groups=z[:,None]+z[None,:]
    return z,p[groups],.5+.5*np.clip(val[k]*np.outer(v,v)*528/len(y),-.9,.9),.5+.5*a/(count+1),.5+.45*np.sign(val[k])*np.where(groups==1,-1,1)
def run(seed):
    rng=np.random.default_rng(seed)
    props=rng.permutation(np.arange(N)%4)[:,None]>>np.arange(2)&1
    pairs=np.column_stack(np.triu_indices(N));rng.shuffle(pairs)
    probe=np.arange(6144)%8==7
    ids=pairs[np.where(probe,rng.integers(132,size=6144),rng.integers(132,528,size=6144))]
    flip=rng.random(6144)<.5;ids[flip]=ids[flip,::-1]
    assert not set(map(tuple,np.sort(ids[probe],1)))&set(map(tuple,np.sort(ids[~probe],1)))
    task=np.array([0,1,0]).repeat(2048)
    target=props[ids[:,0],task]^props[ids[:,1],task]^(rng.random(6144)<.05)
    out=dict(seed=seed)
    for world,y in [('signal',target),('reverse',target^task),('control',rng.integers(2,size=6144))]:
        pred=np.full((6144,6),.5);weight=.5;align=[];trace=[];ex=[]
        for t in range(0,6144,128):
            if t:
                ix=np.arange(max(0,t-512),t);ix=ix[~probe[ix]]
                z,q,d,a,b=fit(ids[ix],y[ix])
                if t<=512:saved=q;old=z
                agree=(z==props[:,task[t]]).mean()
                align.append(max(agree,1-agree))
            else:
                z=old=np.zeros(N,int);q=saved=d=a=b=np.full((N,N),.5);align.append(.5)
            for h in range(t,t+128):
                i,j=ids[h];f=q[i,j];g=saved[i,j]
                row=[weight*g+(1-weight)*f,f,g,d[i,j],a[i,j],b[i,j]]
                pred[h]=row;trace.append(weight)
                if h%2048 in [*range(16),127,128,255,256,383,384,511,512,1023,1024,2046,2047]:
                    ex.append(dict(t=h,ids=[int(i),int(j)],current=z.tolist(),saved=old.tolist(),out=np.round(row,5).tolist(),weight=round(float(weight),5),answer=int(y[h]),probe=bool(probe[h])))
                if not probe[h] and h>=512:
                    weight=.005+.99*weight*(g if y[h] else 1-g)/(row[0] if y[h] else 1-row[0])
        good=(pred>=.5)==y[:,None];loss=-np.log2(np.where(y[:,None],pred,1-pred).clip(1e-12))
        phases=[]
        for j in range(3):
            start=2048*j;end=start+2048
            ix=np.arange(end-512,end);test=ix[probe[ix]]
            phases.append(dict(acc=good[test].mean(0).tolist(),loss=loss[test].mean(0).tolist(),alignment=align[end//128-1],
                early=good[start:start+128].mean(0).tolist(),earlyLoss=loss[start:start+128].mean(0).tolist(),
                curve=np.array(trace[start:end]).reshape(-1,16).mean(1).round(4).tolist()))
        out[world]=dict(phases=phases,examples=ex,accuracy=good.mean(0).tolist(),loss=loss.mean(0).tolist())
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(1680,1700)]))
