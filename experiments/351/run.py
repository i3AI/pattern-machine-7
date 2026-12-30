from pathlib import Path
import json,sys,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.teaching_v1 import Teaching,readout
from pm7.paired_v1 import Paired

def run(seed):
    g=np.random.default_rng(seed)
    n=16384+256+8192
    u=g.uniform(-1,1,(n,2));k=1+.6*u
    distract=g.normal(size=(n,6));offset=g.normal(size=6)
    distract[-4096:]+=3*offset/np.linalg.norm(offset)
    def sensor(v):
        return np.column_stack([v,distract])@np.linalg.qr(g.normal(size=(8,8)))[0]+g.normal(0,.04,(n,8))
    x=sensor(u);b=sensor(g.uniform(-1,1,(n,2)))
    f=g.uniform(-1,1,(n,2));f[-4096:]=g.uniform(.6,1,(4096,2))
    y=(k*f).sum(1)+g.normal(0,.05,n)
    energy=.5*(k*f*f).sum(1)+g.normal(0,.025,n)
    codes=[];online=[];teaching=[];actual=[]
    for mode in ('Feedback','Shuffle','Blind'):
        net=Teaching(seed,mode)
        stream=[]
        pending=None
        for i in range(0,16384,32):
            sl=slice(i,i+32)
            if pending is None:
                batch=net.forward(x[sl],f[sl])
            else:
                prev,cache=pending
                head=net.forward(x[i:i+3],f[i:i+3])
                assert prev.stop-1+3==i+2
                net.update(x[prev],cache,y[prev])
                tail=net.forward(x[i+3:i+32],f[i+3:i+32])
                batch=tuple(np.concatenate(pair) for pair in zip(head,tail))
            stream.extend(batch[2])
            if i==16352:teaching.append([batch[1][0,:2],batch[2][0]])
            pending=sl,batch
        # Allow the final three outcomes to arrive before any new practice.
        net.update(x[sl],batch,y[sl])
        codes.append(x@net.encoder)
        online.append([np.mean((np.array(stream)[s]-y[:16384][s])**2) for s in [slice(1024),slice(-1024,None)]])
        actual.append(net.forward(x[-8192:],f[-8192:])[2])
    codes.extend([Paired(x[:16384],b[:16384]).read(x),x@np.linalg.qr(g.normal(size=(8,2)))[0],x,k])
    train=slice(16128,16384);new=slice(16384,16640);test=slice(16640,None)
    old=np.stack([readout(z,f,y,train,test) for z in codes],1)
    extra=np.stack([readout(z,f,energy,new,test) for z in codes],1)
    assert np.array_equal(old,np.stack([readout(z,f,y,train,test) for z in codes],1))
    p=np.stack([old,extra],2)
    truth=np.column_stack([y[test],energy[test]])
    loss=(p-truth[:,None])**2
    scores=loss.reshape(2,4096,7,2).mean(1)
    gates=np.concatenate([scores[:,0:1]<=1.25*scores[:,5:6]+.002,scores[:,0:1]<=.5*scores[:,1:5]],1)
    examples=[]
    actual=np.stack(actual,1)
    for start in [0,4096]:
        for j in [start,start+loss[start:start+4096,0,0].argmax(),start+loss[start:start+4096,0,1].argmax()]:
            t=j+16640
            examples.append(dict(t=t,x=x[t],force=f[t],codes=[z[t] for z in codes],truth=truth[j],pred=p[j],loss=loss[j],teacher=actual[j]))
    return dict(seed=seed,online=online,teaching=teaching,teacherInput=[x[16352],f[16352],y[16352]],teacherError=((actual-y[test,None])**2).reshape(2,4096,3).mean(1),score=scores,gates=gates,passes=bool(gates.all()),trained=bool(online[0][1]<=.02),examples=examples)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(35100,35120)],default=lambda x:x.tolist(),allow_nan=False))
