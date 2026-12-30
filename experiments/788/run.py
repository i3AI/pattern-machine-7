import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r788.unit import Reader,Relation,P
names=['Outside','Random','Magnitude','All','Bias','Independent','Average']
def source(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    idx=np.random.default_rng([750,k]).permutation(3072)[1680:2640]
    ink=np.pad(pix[k,idx].reshape(3,4480,14)/255,((0,0),(0,0),(1,1)))
    start=131072+17920*k
    txt=(here.parent/'618/corpus.txt').read_bytes()[start:start+17920]
    bits=np.unpackbits(np.frombuffer(txt,np.uint8)).reshape(2,4480,16)
    return np.vstack([ink[0],bits[0],ink[1],bits[1],ink[2]]),np.array(data['indices'])[k,idx]
def run(k):
    x,ids=source(k);u=Reader();units=[Relation(),Relation()]
    perm=np.random.default_rng([783,k]).random(x.shape).argsort(1)
    rng=np.random.default_rng([788,k]);actions=[];p=[];logs=[[] for _ in range(10)]
    for t in range(0,len(x),64):
        q=perm[t:t+64];a=u.act(q,'Random' if t//64%4==0 else 'Goal')
        values=x[t+np.arange(64)[:,None],a]
        p.append(u.infer(q,a,values));actions.append(a)
        for j,h in enumerate([1,4]):
            I,out,F,pick=units[j].step(a,values,u.v,h,rng)
            if t%4480<2240:continue
            logs[t//4480*2+j].append(np.column_stack([t+I,F,pick,out.reshape(len(I),42)]))
    a=np.vstack(actions);np.save(here/f'a{k}.npy',a);np.save(here/f'p{k}.npy',np.vstack(p))
    data=[];cost=[]
    for l,L in enumerate(logs):
        b=np.vstack(L);t=b[:,0].astype(int);h=[1,4][l%2];A=a[t]
        y=2*x[(t+h)[:,None],A]-1;Y=y[:,P].prod(2)
        pred=b[:,8:].reshape(len(t),7,6);e=((pred-Y[:,None])**2).mean(2)
        cost.append(e.mean(0));np.save(here/f'b{k}_{l}.npy',b)
        def ex(i):
            return dict(t=t[i],a=A[i],x=2*x[t[i],A[i]]-1,f=b[i,1:5],pick=b[i,5:8],pred=pred[i],true=Y[i])
        data.append([ex(0),ex(e[:,0].argmax())])
    cost=np.array(cost)
    return dict(k=k,data=data,cost=cost,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([788,1]).integers(0,12,(50000,12))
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
