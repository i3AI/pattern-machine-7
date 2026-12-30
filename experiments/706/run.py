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

from pm7.integrated.r706.unit import Memory,measure,forecast
def run(k):
    Y=streams(k)
    basis=np.linalg.qr(np.random.default_rng([706,k,0]).normal(size=(8,8)))[0]
    nets=[Memory() for _ in range(8)]
    copies=[Memory(),Memory()]
    scores=np.zeros((2,2,128,4,8))
    counts=np.zeros((2,2,8,8),int)
    cases=[[None,None] for _ in range(2)]
    for v in range(2):
        for i in (k%2,1-k%2):
            r=np.random.default_rng([706,k,1,v,i])
            nets[5]=copies[i]
            worst=[-1,-1]
            for t,b in enumerate(Y[i][0].reshape(2,128,34,4,8)[v]):
                h,x,_,z=b.transpose(1,0,2)
                if v:x=-np.roll(x,3,axis=1)
                q=r.normal(size=(34,4));q/=np.linalg.norm(q,axis=1,keepdims=True)
                g=np.vstack([q[:26]@basis[:,:4].T,q[26:]@basis[:,4:].T])
                uniform=r.integers(0,8,34);coin=r.random(34)
                offers=[net.offer(h,g,l,uniform,coin) for l,net in enumerate(nets)]
                ix=np.stack([a[0] for a in offers],1)
                seen=np.stack([measure(x,j) for j in ix.T],1)
                p=np.stack([forecast(a,u) for a,u in zip(offers,seen.T)],1)
                target=(g*(z-h)).sum(1)
                reg=abs(target[:,None])-np.where(p>=0,1,-1)*target[:,None]
                mse=(p-target[:,None])**2
                for m,(start,end) in enumerate([(0,26),(26,34)]):
                    scores[i,v,t,2*m:2*m+2]=[e[start:end].mean(0) for e in (reg,mse)]
                    if v:
                        def save(j):
                            return dict(t=t,j=int(j),h=h[j],g=g[j],z=z[j],ix=ix[j],seen=seen[j],p=p[j],target=target[j],value=offers[0][4][j],bonus=offers[0][5],n=nets[0].s[:,0,0].copy())
                        if t==0:cases[i][m]=[save(start),None]
                        a=start+reg[start:end,0].argmax()
                        if reg[a,0]>worst[m]:
                            worst[m]=reg[a,0];cases[i][m][1]=save(a)
                for l,net in enumerate(nets):
                    if l!=7:counts[i,v,l]+=np.bincount(ix[:26,l],minlength=8)
                    if l==6:net.privileged(h[:26],x[:26],z[:26])
                    else:net.learn(h[:26],ix[:26,l] if l!=7 else [],seen[:26,l],z[:26])
    cost=scores[:,1].mean(1).reshape(8,8)
    return dict(k=k,data=cases,cost=cost,counts=counts,first=scores[:,0].mean(1).reshape(8,8),early=scores[:,1,:16].mean(1).reshape(8,8),late=scores[:,1,64:].mean(1).reshape(8,8),win=cost[:,0]<cost[:,1]),scores
def stats(a):
    idx=np.random.default_rng([706,2]).integers(0,12,(50000,12))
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
