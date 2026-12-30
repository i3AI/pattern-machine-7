import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
import copy,base64,zlib
def streams(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    img=pix[k,np.random.default_rng([682,k]).permutation(3072),:,3:11].reshape(-1,8)/255-.5
    code=(here.parent/'434/code.txt').read_bytes()[38080*k:38080*(k+1)]
    bits=np.unpackbits(np.frombuffer(code,np.uint8)).reshape(-1,8)-.5
    n=256*136;j=((n+13)//14)*14
    return [(bits[:n],bits[n:]),(img[:n],img[j:j+24*136])]

from pm7.integrated.r707.unit import Model,answer
def run(k):
    Y=streams(k)
    basis=np.linalg.qr(np.random.default_rng([706,k,0]).normal(size=(8,8)))[0]
    nets=[Model(),Model()]
    scores=np.zeros((2,2,2,128,2,8))
    cases=[None]*4
    for v in range(2):
        for i in (k%2,1-k%2):
            r=np.random.default_rng([706,k,1,v,i])
            worst=[-1,-1]
            for t,b in enumerate(Y[i][0].reshape(2,128,34,4,8)[v]):
                h,x,_,z=b.transpose(1,0,2)
                if v:x=-np.roll(x,3,axis=1)
                q=r.normal(size=(34,4));q/=np.linalg.norm(q,axis=1,keepdims=True)
                g=q[26:]@basis[:,4:].T
                uniform=r.integers(0,8,34);r.random(34)
                y=((z[26:]-h[26:])*g).sum(1)
                for l,net in enumerate(nets):
                    out,beta,s=net.issue(h[26:],g,i)
                    p=np.stack([answer(a,x[26:]) for a in out],1)
                    err=(p-y[:,None])**2
                    scores[l,i,v,t]=[err.mean(0),(abs(y[:,None])-np.where(p>=0,1,-1)*y[:,None]).mean(0)]
                    if v:
                        def save(j):
                            ix=np.array([a[0][j] for a in out])
                            return dict(t=t,j=int(j+26),ix=ix,h=h[j+26],z=z[j+26],g=g[j],p=p[j],target=y[j],seen=np.where(ix>=0,x[j+26,ix],0),slow=beta@g[j],recent=s[2]@g[j],sd=s[3])
                        if not t:cases[2*l+i]=[save(0),None]
                        j=err[:,0].argmax()
                        if err[j,0]>worst[l]:
                            worst[l]=err[j,0];cases[2*l+i][1]=save(j)
                    idx=uniform[:26] if not l else np.repeat(np.arange(8),26)
                    net.update(h[:26],idx,x[np.arange(len(idx))%26,idx],z[:26],i)
    def avg(v,t):return scores[:,:,v,t].mean(2).reshape(8,8)
    cost=avg(1,slice(None))
    return dict(k=k,data=cases,cost=cost,first=avg(0,slice(None)),early=avg(1,slice(16)),late=avg(1,slice(64,None)),win=cost[:,0]<cost[:,1]),scores
def stats(a):
    idx=np.random.default_rng([707,1]).integers(0,12,(50000,12))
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
