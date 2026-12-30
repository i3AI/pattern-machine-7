import sys,json,numpy as np,runpy
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.request_v1 import Unit,gain,cooperative,reader,project,answer
data=runpy.run_path(str(here.parent/'343/run.py'))['data']
def run(seed):
    X,_,Y=data(seed)
    test=np.array([1,4,8,16])
    learned=np.setdiff1d(np.arange(1,17),test)
    rng=np.random.default_rng([seed,344])
    periods=[];examples=[];gates=[]
    for start,end in [(8192,16368),(16384,20458)]:
        sums=np.zeros((2,8,2));n=np.zeros(2)
        requests=np.zeros((3,2))
        cases=[]
        for t in range(start,end,512):
            tr=np.arange(t-22-4096,t-22)
            ix=np.arange(t,min(t+512,end))
            assert tr[-1]+22<t and ix[-1]+22<len(Y)
            center=X[:,tr].mean(1,keepdims=True)
            x=X[:,tr]-center;v=X[:,ix]-center
            y=Y[tr[:,None]+learned].reshape(len(tr),-1)
            y-=y.mean(0)
            target=Y[tr[:,None]+test].reshape(len(tr),16)
            mean=target.mean(0)
            target-=mean
            intercept=project(mean[None])[0]
            a,b=cooperative(x,v,y,seed%2,2)
            ctrain,c,_=reader(a,b,target)
            _,eight,_=reader(*cooperative(x,v,y,seed%2,4),target)
            A=np.column_stack([x[0],x[1][:,4:]])
            B=np.column_stack([v[0],v[1][:,4:]])
            u=Unit(A);u.fit(target,8)
            _,joint,_=reader(u.code,B@u.P,target)
            ftrain,_,w=reader(A,B,target)
            sigma=np.sqrt(np.mean((ftrain-ctrain)**2,0))
            scale=np.abs(ftrain+intercept).mean(0)
            # All messages, coefficients and calibration tables fixed before questions.
            q=rng.random((len(ix),8)).argsort(1)[:,:4]*16+rng.integers(16,size=(len(ix),4))
            rows=np.arange(len(ix))[:,None]
            compact=(c+intercept)[rows,q]
            benefit=gain(compact,sigma[q])
            ask=np.stack([benefit.argmax(1),np.abs(compact).argmin(1),rng.integers(4,size=len(ix))],1)
            late=np.argsort(-scale[q],axis=1)[:,:2]
            extended,parts=answer(v,w,q,intercept)
            assert np.allclose(extended,(project(B@w)+intercept)[rows,q],atol=2e-6)
            pred=np.stack([compact.copy() for _ in range(4)]+[(eight+intercept)[rows,q],(joint+intercept)[rows,q],intercept[q],extended],1)
            for j in range(3):
                k=ask[:,j:j+1]
                reply,_=answer(v,w,q[rows,k],intercept)
                pred[rows,j,k]=reply
                requests[j]+=np.bincount((q[rows,k]//16%2).ravel(),minlength=2)
            pred[rows,6,late]=answer(v,w,q[rows,late],intercept)[0]
            truth=project(Y[ix[:,None]+test].reshape(len(ix),16))[rows,q]
            loss=abs(truth[:,None])-np.where(pred>=0,1,-1)*truth[:,None]
            err=(pred-truth[:,None])**2
            for j in range(2):
                mask=q//16%2==j
                n[j]+=mask.sum()
                sums[j]+=np.stack([(loss*mask[:,None]).sum((0,2)),(err*mask[:,None]).sum((0,2))],1)
            def record(i):
                return dict(t=ix[i],q=q[i],input=v[:,i],message=b[i].astype(np.float32),pred=pred[i],truth=truth[i],loss=loss[i],ask=ask[i],late=late[i],parts=parts[i],intercept=intercept[q[i]],gain=benefit[i],sigma=sigma[q[i]])
            L=loss.mean(2)
            cases.extend([record(i) for i in (0,L[:,0].argmax(),(L[:,3]-L[:,0]).argmax())])
        avg=sums.sum(0)/n.sum()
        r=avg[:,0];best=r[4:7].min()
        gates.append([r[0]<=.90*r[3],r[0]<=.95*r[2],r[0]<=1.05*best+.002,r[0]<=r[3]-.25*max(0,r[3]-r[7]),r[0]<=.95*r[1],r[0]<=.95*best])
        periods.append(dict(total=avg,fields=sums/n[:,None,None],count=n,requests=requests))
        examples.extend([cases[0],max(cases,key=lambda e:e['loss'][0].sum()),max(cases,key=lambda e:e['loss'][3].sum()-e['loss'][0].sum())])
    ok=np.all(gates,0)
    return dict(seed=seed,periods=periods,examples=examples,gates=gates,passes=bool(ok[:4].all()),margin=bool(ok[4]),wins=bool(ok[5]))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(34400,34420)],default=lambda x:x.tolist(),allow_nan=False))
