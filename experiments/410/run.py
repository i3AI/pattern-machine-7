from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.byte_bank_v1 import byte_bank
from pm7.phase_v1 import fit

def corpus(shuffle):
    folder=here.parent/'223'
    z=np.frombuffer((folder/'corpus.txt').read_bytes(),np.uint8).copy()
    sizes=json.loads((folder/'lengths.json').read_text())
    ends=np.cumsum(np.array(sizes)+1);ends[-1]-=1
    assert len(z)==ends[-1] and len(ends)==200
    rng=np.random.default_rng(12500)
    if shuffle:
        for i,n in zip([0,*ends[:-1]],sizes):z[i:i+n]=rng.permutation(z[i:i+n])
    return z,ends

def run(shuffle):
    z,ends=corpus(shuffle)
    a=((z>=65)&(z<=90))|((z>=97)&(z<=122));b=(z>=48)&(z<=57);c=((z>=9)&(z<=13))|(z==32)
    sums=np.vstack([np.zeros(4),np.cumsum(np.column_stack([a,b,c,~(a|b|c)]),0)])
    def freq(t,n):return (sums[t+n]-sums[t])/n
    def origins(i,j):return np.arange((ends[i-1]+7)//8*8,min(ends[j-1]-128+1,len(z)//512*512+1),8)
    tr=origins(60,120);tests=[origins(i,i+10) for i in range(120,200,10)]
    te=np.concatenate(tests);t=np.r_[tr,te];n=len(tr);k=t//8-1
    Y=np.column_stack([freq(t,8),freq(t+64,64)])
    records=[int(q[0]) for q in tests]
    Z,local=byte_bank(z,records)
    def mean8(x):return np.lib.stride_tricks.sliding_window_view(x,8,axis=0).mean(2)[k-7]
    m=Z[k,:4];slow=mean8(Z[:,4:6])
    arrays=[np.column_stack([m,slow]),m,slow,np.column_stack([m,mean8(Z[:,:4])]),np.column_stack([Z[k,6:],mean8(Z[:,6:])]),np.column_stack([freq(t-8,8),freq(t-64,64)]),np.empty((len(k),0))]
    pred=[];weights=[];examples=[]
    for x in arrays:
        mu=x[:n].mean(0);std=np.maximum(x[:n].std(0),1e-6)
        X=np.column_stack([np.ones(len(k)),(x-mu)/std])
        w=fit(X[:n],Y[:n]);weights.append(w)
        pred.append(X[n:]@w);examples.append(X[n:][np.searchsorted(te,records)])
    pred=np.stack(pred,1)
    err=((pred-Y[n:,None])**2).reshape(len(te),7,2,4).mean(3)
    def scores(r):return r.mean(0)
    cuts=np.cumsum([len(q) for q in tests])[:-1]
    windows=np.array([scores(r) for r in np.split(err,cuts)])
    avg=scores(err)
    def gates(v):return [bool(np.all(v[0]<=.95*v[6])),bool(v[0,1]<=.97*min(v[1,1],v[3,1]))]
    flags=np.array([gates(r) for r in windows])
    def example(j,q):
        i=np.searchsorted(te,q)
        return dict(t=q,local=local[q],last=z[q-8:q],near=z[q:q+8],far=z[q+64:q+128],inputs=[x[j] for x in examples],target=Y[n+i],pred=pred[i])
    return dict(shuffle=shuffle,score=avg,windows=windows,flags=flags,train=[tr[0],tr[-1],n],counts=[len(q) for q in tests],examples=[example(j,q) for j,q in enumerate(records)],weights=weights,log=np.column_stack([te,Y[n:],pred.reshape(len(te),-1)]),passes=bool(gates(avg)[0] and flags[:,0].sum()>=6 and np.all(avg[0]<=1.15*avg[4])),gain=gates(avg)[1],six=bool(flags[:,1].sum()>=6))
if __name__=='__main__':
    rows=[run(j) for j in (False,True)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
