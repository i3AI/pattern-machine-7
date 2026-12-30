import numpy as np,json,sys,base64,zlib
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r842.unit import *
def digits(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    assert len(np.unique(d['indices']))==12*3072
    return np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,14,14)[k]/255

def stream(k):
    def bits(path,start,n):
        return np.unpackbits(np.frombuffer((here.parent/path).read_bytes(),np.uint8,n*3//2,start)).reshape(-1,12).astype(float)
    rows=digits(k)[:,1:13,1:13].reshape(-1,12)
    r=np.random.default_rng([842,k])
    eye=np.eye(12)
    wire=eye[r.random((4,12)).argsort(1)]
    train,test=[np.array([(i,j) for i in range(4) for j in range(4) if (i+j)%2==a]) for a in range(2)]
    cmd=r.integers(12,size=2048)
    before=np.take_along_axis(rows[24576:26624],r.random((2048,12)).argsort(1),axis=1)
    after=np.einsum('bij,bj->bi',np.concatenate([wire,compose(wire,train)])[cmd],before)
    def mask(s):return r.random(s).argsort(-1)<6
    practice=(before,after,mask(before.shape),mask(after.shape),cmd)
    ink=rows[26624:30720]
    code=np.tile(bits('434/code.txt',36864*k+35328,1024),(4,1))
    prose=bits('618/corpus.txt',344064+6144*k,4096)
    x=np.vstack([z[i:i+2048] for i in (0,2048) for z in (ink,code,prose)]).reshape(-1,16,12)
    return practice,wire,test,x,mask(x.shape),r.integers(12,size=len(x)),r.choice([-1,1],len(x)),r.random((len(x),8)).argsort(1)
def run(k):
    practice,wire,test,x,m,pos,sign,order=stream(k)
    c,count=association(*practice)
    true=compose(wire,test)
    with np.load(here.parent/f'841/raw{k}.npz') as z:D=planning(z,x,m,c,test,true)
    n=np.arange(len(x))
    P=np.einsum('mkbi,bmi->bmk',D['maps'][:,:,pos,:],D['inp'])
    choice=np.take_along_axis(order[:,None,:],(np.take_along_axis(P,order[:,None,:],2)*sign[:,None,None]).argmax(2)[:,:,None],2)[:,:,0]
    D.update(c=c,count=count,P=P,choice=choice)
    np.savez(here/f'raw{k}.npz',**D)
    data=[];cost=[]
    for j in range(3):
        idx=n[(n//128%3==j)&(n%128<127)]
        for target in [x[:,0],x.mean(1)]:
            truth=np.einsum('kbi,bi->bk',true[:,pos[idx],:],target[idx+1])
            val=truth*sign[idx,None]
            regret=val.max(1)[:,None]-np.take_along_axis(val,choice[idx],1)
            error=((P[idx]-truth[:,None])**2).mean(2)
            def ex(t):
                i=idx[t]
                return dict(i=i,x=np.where(m[i],x[i],-1),pos=pos[i],sign=sign[i],pairs=test,truth=truth[t],pred=P[i],choice=choice[i],F=D['F'][i],S=D['S'][i],M=D['M'][i],past=D['states'][i],inp=D['inp'][i],maps=D['maps'][:,:,pos[i]])
            for e in [regret,error]:
                cost.append(e.mean(0));data.append([ex(0),ex(e[:,0].argmax())])
    cost=np.stack(cost)
    return dict(k=k,cost=cost,data=data,win=cost[:,0]<cost[:,1]),cost
def stats(a):
    idx=np.random.default_rng([842,1]).integers(0,12,(50000,12))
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
