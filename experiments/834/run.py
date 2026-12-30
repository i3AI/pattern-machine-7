import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r834.unit import *
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def stream(k):
    ink=np.packbits(digits(k)[:,:,3:11].reshape(-1,8)[:8192]>=.5,axis=1)
    code=np.frombuffer((here.parent/'434/code.txt').read_bytes(),np.uint8,8192,36864*k+24576)
    return np.stack([ink.reshape(8,1024),code.reshape(8,1024)],1).ravel()
def run(k):
    y=stream(k)
    arr=np.lib.stride_tricks.sliding_window_view(y,5)
    data=[];cost=[];counts=[];examples={};raw=[]
    for i in range(4096,len(y),1024):
        z=arr[max(0,i-4100):i+1020]
        n=len(z)-1024
        P,C,L,V=predict(z[:,:4],z[:n,4])
        assert np.allclose(P.sum(2),1) and (P>0).all()
        ids=key(z[:,:4]);novel=~np.isin(ids[n:],ids[:n])
        scores=P[np.arange(1024),:,z[n:,4]]
        raw.append(np.column_stack([novel,scores,C,L,V]))
        for j in range(4):
            if i//1024%2!=j//2:continue
            idx=np.flatnonzero((novel|(j%2==1))&(np.arange(1024)>=4))
            if not len(idx):continue
            for a in [idx[0],idx[scores[idx,0].argmin()]]:
                examples[i+a]=dict(i=i+a,x=z[n+a,:4],truth=z[n+a,4],pred=P[a],code=C[a],labels=L[a],surface=V[a])
    raw=np.vstack(raw)
    np.save(here/f'raw{k}.npy',raw)
    t=np.arange(4096,len(y))
    for j in range(4):
        idx=np.flatnonzero((t//1024%2==j//2)&(t%1024>=4)&((raw[:,0]>0)|(j%2==1)))
        cost.append(-np.log2(raw[idx,1:6]).mean(0));counts.append(len(idx))
        data.append([examples[t[idx[0]]],examples[t[idx[raw[idx,1].argmin()]]]])
    cost=np.stack(cost)
    return dict(k=k,data=data,cost=cost,counts=counts,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([834,1]).integers(0,12,(50000,12))
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(4) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(np.stack([r['cost'] for r in rows])))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))
