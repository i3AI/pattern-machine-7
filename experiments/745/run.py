import numpy as np,sys,json
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
import base64,zlib
def stream(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    img=pix[k,np.random.default_rng([682,k]).permutation(3072),:,3:11].reshape(-1,8)/255-.5
    code=(here.parent/'434/code.txt').read_bytes()[38080*k:38080*(k+1)]
    bits=np.unpackbits(np.frombuffer(code,np.uint8)).reshape(-1,8)-.5
    return np.vstack([np.stack([bits[:34816].reshape(34,1024,8),img[:34816].reshape(34,1024,8)],1).reshape(-1,8),bits[34816:34820]]).reshape(-1,32)
from pm7.integrated.r745.unit import Memory,prepare,answer,windows
names=['Joint','Separate','Mean','Local','Flat','Given']
H=np.array([[1,1,1,1],[1,1,-1,-1],[1,-1,1,-1],[1,-1,-1,1]])/4
def trials(k):
    r=np.random.default_rng([745,k])
    for x in stream(k)[:-1].reshape(68,256,4,8):
        v=np.ones_like(x,bool);v[np.arange(256),r.integers(1,4,256)]=False
        a=r.normal(size=(248,3,3));a/=np.linalg.norm(a,axis=2,keepdims=True)
        yield H@x,v,a
def run(k):
    mem=Memory();full=Memory()
    saved=[];cases=[[None,None] for _ in range(4)];worst=np.full(4,-1.);cost=[]
    for j,(x,v,a) in enumerate(trials(k)):
        if j>=44:
            h=windows(x[:,0],np.arange(248));m=x[4:252,0]
            s=mem.read();g=full.read()
            prep={b:prepare(g if b=='Given' else s,b,h,m) for b in ['Joint','Local','Flat','Given']}
            outputs=[];errors=[]
            for u,A in enumerate([a,np.eye(3)[abs(a).argmax(2)]]):
                l=A[:,0];t=A[:,1:]
                y=np.einsum('ni,nij->nj',l,x[4:252,1:])
                truth=np.einsum('nhi,nhij->nhj',t,np.stack([x[5:253,1:],x[8:,1:]],1))
                p=np.stack([answer(prep.get(b,prep['Joint']),l,y,t,b) for b in names],2)
                err=((p-truth[:,:,None])**2).mean(3)
                errors.append(err.mean(0));outputs.append(p)
                i=2*(j%2)+u
                def ex(z):return dict(t=j,j=int(z+4),past=h[z].reshape(4,8),mean=m[z],l=l[z],y=y[z],weights=t[z],target=truth[z],p=p[z])
                if j<46:cases[i][0]=ex(0)
                z=err[:,:,0].mean(1).argmax()
                if err[z,:,0].mean()>worst[i]:cases[i][1]=ex(z);worst[i]=err[z,:,0].mean()
            saved.append(outputs);cost.append(errors)
        mem.learn(x,v);full.learn(x,np.ones_like(v))
    np.save(here/f'pred{k}.npy',np.array(saved,dtype='float32'))
    scores=np.array(cost)
    cost=scores.reshape(12,2,2,2,6).mean(0).reshape(8,6)
    return dict(k=k,data=cases,cost=cost,win=cost[:,0]<cost[:,1]),scores
def stats(a):
    idx=np.random.default_rng([745,1]).integers(0,12,(50000,12))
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
