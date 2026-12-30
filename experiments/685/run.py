from pathlib import Path
import json,numpy as np,sys
from concurrent.futures import ProcessPoolExecutor
here=Path(__file__).resolve().parent;sys.path.insert(0,str(here.parents[1]))
from pm7.integrated.r685.unit import Net,corr
import copy,base64,zlib
def raw(k):
    data=json.loads((here.parent/'581/digits.txt').read_text())
    pix=np.frombuffer(zlib.decompress(base64.b85decode(data['pixels'])),np.uint8).reshape(12,3072,14,14)
    img=pix[k,np.random.default_rng([682,k]).permutation(3072),:,3:11].reshape(-1,8)/255-.5
    code=(here.parent/'434/code.txt').read_bytes()[38080*k:38080*(k+1)]
    bits=np.unpackbits(np.frombuffer(code,np.uint8)).reshape(-1,8)-.5
    n=256*136;j=((n+13)//14)*14
    return [(bits[:n],bits[n:]),(img[:n],img[j:j+24*136])]
def streams(k):
    result=[]
    for d,(a,b) in enumerate(raw(k)):
        mu=a[:2176].mean(0);s=.2/np.maximum(.02,a[:2176].std(0))
        result.append(((a[2176:]-mu)*s,(b-mu)*s*np.random.default_rng([685,k,d]).choice([-1,1],8)))
    return result

def probe(train,test):
    X=np.vstack([v[-17:-1] for v in train])
    T=np.vstack([v[-16:,19:] for v in train])
    A=X[:,:16];A=A-A.mean(0)
    W=np.linalg.solve(A.T@A+np.eye(16),A.T@(T-T.mean(0)))
    def fit(v):
        B=v[:-1];Y=v[1:,19:]
        def read(i):
            return np.stack([T[X[:,i]==j].mean(0) if np.any(X[:,i]==j) else T.mean(0) for j in B[:,i]])
        P=np.stack([read(16),read(17),np.broadcast_to(T.mean(0),Y.shape),read(18),B[:,19:],T.mean(0)+(B[:,:16]-X[:,:16].mean(0))@W],1)
        return dict(x=B,p=P,y=Y,loss=((P-Y[:,None])**2).mean((0,2)))
    return [fit(v) for v in test]
def play(net,y,k,d,train):
    r=np.random.default_rng([682,k,2,d]);H=[];Q=[];features=[];cases=[];worst=-1
    for t,block in enumerate(y.reshape(-1,136,8)):
        V=net.issue(block,d);x,h,der,v,out,pred,p,mix=V
        target=np.stack([block[1:129],block[4:132]],2)
        err=(p-target[:,None])**2
        H.append(err.mean((0,2)).T);Q.append(mix[:,0])
        if not train:
            loss=err[:,0].mean((1,2));j=loss.argmax()
            if loss[j]>worst:
                def sample(i):
                    return dict(t=t,j=int(i),x=x[i],msg=out[i],W=net.W,bias=net.bias,mix=mix,pred=pred[i],p=p[i],target=target[i])
                if not cases:cases.append(sample(24))
                cases[1:]=[sample(j)];worst=loss[j]
        net.observe(V,block,r.choice([-1,1],(128,8,2)),train)
        features.append(np.r_[net.feature,net.q[[0,4]],d,corr(block,14)])
    return np.stack(H),cases,np.stack(Q),np.stack(features)
def run(k):
    Y=streams(k);scores=[];data=[];choices=[];slow=[]
    for a in range(2):
        net=Net(k);train=[];test=[];cases=[];tr=[];te=[];fit=[];ev=[]
        for d in (a,1-a):
            loss,_,q,f=play(net,Y[d][0],k,d,True);train.append(loss);tr.append(q);fit.append(f)
            for h in ([a] if d==a else [a,1-a]):
                loss,samples,q,f=play(copy.deepcopy(net),Y[h][1],k,h,False)
                test.append(loss);cases.append(samples);te.append(q);ev.append(f)
        slow.append(probe(fit,ev[1:]))
        choices.append(np.concatenate(tr+te))
        scores.append(np.concatenate(train+test));data.append(cases)
    H=np.stack(scores);cost=[]
    for d in range(2):
        for B in (H[d,480:504],H[d,504:528],H[1-d,528:],H[d,504:508],H[1-d,240:272]):
            cost.extend([B.mean((0,1)),*B.mean(0)])
    cost=np.stack(cost)
    return dict(k=k,data=data,slow=slow,choices=choices,cost=cost,win=cost[:,0]<cost[:,3]),H
def stats(rows):
    idx=np.random.default_rng([685,2]).integers(0,12,(50000,12));a=np.stack([r['cost'] for r in rows])
    out=[]
    for v in a.transpose(1,0,2):
        x=v-v[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
        out.append(np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1))
    slow=np.array([[r['loss'] for pair in row['slow'] for r in pair] for row in rows]).mean(1)
    x=slow-slow[:,:1];lo,hi=np.percentile(x[idx].mean(1),[2.5,97.5],axis=0)
    return [*out,np.stack([x.mean(0),lo,hi,(x>0).sum(0),x.min(0),x.argmin(0)],1)]
if __name__=='__main__':
    with ProcessPoolExecutor(2) as pool:rows,scores=zip(*pool.map(run,range(12)))
    np.save(here/'scores.npy',np.stack(scores))
    for f,obj in [('results',rows),('estimates',stats(rows))]:
        (here/(f+'.json')).write_text(json.dumps(obj,default=lambda v:v.tolist(),allow_nan=False))

