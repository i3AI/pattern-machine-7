from pathlib import Path
import json,numpy as np,sys,base64,zlib
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r661.unit import Unit,predict
from concurrent.futures import ProcessPoolExecutor
def stream(k):
    d=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(d['pixels'])),np.uint8).reshape(12,3072,196)
    p=308000+3200*k
    bits=np.unpackbits(np.frombuffer((here.parent/'434/code.txt').read_bytes()[p:p+3200],np.uint8)).reshape(2,2,6400)-.5
    img=pix[k,np.random.default_rng([651,k]).permutation(3072)[2557:2688]].ravel()[:25600].reshape(2,2,6400)/255-.5
    a,b=(bits,img) if k%2==0 else (img,bits)
    rng=np.random.default_rng([661,k])
    return np.stack([a[0],b[0],a[1],b[1]]),rng.permutation(16),rng.permutation([1,2,3]),rng.integers(3,size=(4,2048)),rng.choice([-.5,.5],(4,2048,2))
def block(tape,perm,cmd,a):
    p=np.cumsum(cmd[a])-cmd[a];n=p[:,None]+cmd
    def obs(j):return tape[:,j[:,None]+np.arange(8)].transpose(1,0,2).reshape(-1,16)[:,perm]
    return np.column_stack([np.ones(len(p)),obs(p)]),obs(p+cmd[a]),tape[:,n].transpose(1,0,2)
def metrics(pred,target,g):
    err=(pred-target[:,None])**2;loss=(target-g[:,:,None])**2
    cost=(pred-g[:,None,:,None])**2
    z=np.concatenate([cost,cost.mean(2,keepdims=True)],2).argmin(-1)
    real=np.concatenate([loss,loss.mean(1,keepdims=True)],1)
    regret=np.take_along_axis(real[:,None],z[...,None],3)[...,0]-real.min(2)[:,None]
    return np.concatenate([err.mean(-1),err.mean((2,3))[...,None],regret],2).transpose(0,2,1),z
def run(k):
    tapes,perm,c,A,G=stream(k);u=Unit();hist=[];cases={};T=[]
    for j,tape in enumerate(tapes):
        X,F,Y=block(tape,perm,c,A[j]);r=j//2
        for t in range(0,len(X),64):
            q=slice(t,t+64);x=X[q];a=A[j,q]
            ids,raw,fs,h=u.fit(r)
            pred=predict(x,fs,h);score,z=metrics(pred,Y[q],G[j,q])
            hist.append(score);T.append(ids[:,1:])
            if t>=1024:
                for i in (0,int(np.argmax(score[:,5,0]))):
                    if j not in cases or score[i,5,0]>cases[j][0]:
                        item=dict(t=t+i,x=x[i],a=int(a[i]),goal=G[j,t+i],y=Y[t+i],choice=z[i],pred=pred[i],ids=ids[:,1:]-1,raw=raw[1:]-1,msg=[x[i]@f for f in fs],next=x[i]@u.W,actual=F[t+i])
                        cases[j]=(score[i,5,0],item if j not in cases else cases[j][1],item)
            u.add(x,a,F[q],Y[q][np.arange(64),r,a],r)
    hist=np.concatenate(hist).reshape(4,2048,6,8)
    cost=hist[[k%2+2,3-k%2,k%2,1-k%2],1024:].mean(1).reshape(24,8)
    return dict(k=k,cost=cost,win=cost[:,0]<cost[:,1],trace=np.array(T)-1,cmd=c,perm=perm,samples=[v for j in range(4) for v in cases[j][1:]]),hist
def stats(rows):
    idx=np.random.default_rng([661,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    return np.stack(out)
if __name__=='__main__':
    with ProcessPoolExecutor(3) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

