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

from pm7.integrated.r709.unit import Net,predict
def run(k):
    Y=streams(k);net=Net()
    scores=np.zeros((2,2,128,3,8));cases=[None,None]
    freq=np.zeros((2,2,8))
    for v in range(2):
        for i in (k%2,1-k%2):
            r=np.random.default_rng([709,k,v,i])
            worst=-1
            for t,b in enumerate(Y[i][0].reshape(2,128,34,4,8)[v]):
                h,x,_,z=b.transpose(1,0,2)
                if v:x=-np.roll(x,3,axis=1)
                g=r.normal(size=(8,2,8));g/=np.linalg.norm(g,axis=2,keepdims=True)
                j=r.integers(0,8,26)
                offer=net.issue(h,g)
                ix,cs,s,maps=offer
                seen=x[np.arange(8)[:,None,None],ix];seen[:,:,7]=0
                p=predict(offer,seen)
                y=np.column_stack([z[:27],sum(z[u:u+27] for u in range(4,8))/4])
                target=((z[:8]-h[:8])[:,None]*g).sum(2)
                pred=((p[:,:,:,:8]-h[:8,None,None])*g[:,:,None]).sum(3)
                reg=abs(target[:,:,None])-np.where(pred>=0,1,-1)*target[:,:,None]
                scores[i,v,t,0]=reg.mean((0,1))
                scores[i,v,t,1:]=((p-y[:8,None,None,:])**2).reshape(8,2,8,2,8).mean((0,1,4)).T
                freq[i,v]+=(ix!=ix[:,:,:1]).mean((0,1))/128
                if v:
                    def save(q):
                        return dict(t=t,j=int(q),h=h[q],g=g[q],ix=ix[q],seen=seen[q],p=p[q],y=y[q],target=target[q],pred=pred[q],context=[c[q] for c in cs[:4]])
                    if not t:cases[i]=[save(0),None]
                    a=reg[:,0,0].argmax()
                    if reg[a,0,0]>worst:
                        worst=reg[a,0,0];cases[i][1]=save(a)
                net.learn(h,j,x[np.arange(8,34),j],z,y,offer)
    def avg(v,t):return scores[:,v,t].mean(1).reshape(6,8)
    cost=avg(1,slice(None))
    return dict(k=k,data=cases,cost=cost,first=avg(0,slice(None)),early=avg(1,slice(16)),late=avg(1,slice(64,None)),change=freq[:,1],win=cost[:,0]<cost[:,4]),scores
def stats(a):
    idx=np.random.default_rng([709,1]).integers(0,12,(50000,12))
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
