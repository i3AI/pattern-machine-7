import numpy as np,sys,json
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.match_v1 import Match
from pm7.bank_v1 import ridge
from pm7.replay_v1 import tasks
def run(s,k):
    rng=np.random.default_rng([s,k])
    w=np.linalg.qr(rng.normal(size=(k,6,6)))[0]
    w[k//2:]*=[.4,.55,.7,.85,1,1.15]
    m=Match(2*k)
    audit=np.zeros((2*k,k),int)
    records=[[] for _ in range(2*k)]
    for half in np.arange(k).reshape(2,-1):
        for _ in range(80):
            for i in rng.permutation(half):
                x=rng.uniform(-1,1,(16,6));y=x@w[i]+rng.normal(0,.03,x.shape)
                j=m.learn(x,y)
                records[j].append((y,x))
                audit[j,i]+=1
    for j,rev in enumerate(m.reverse.maps()):
        assert np.allclose(rev,ridge(*[np.concatenate(v) for v in zip(*records[j])]))
    assert (audit.sum(0)==80).all()
    slots=audit[:m.bank.size].argmax(1)
    valid=m.bank.size==k and (audit.max(0)==80).all() and len(set(slots))==k
    x,y,p=tasks(w,rng,32)
    assert len(x)==32*k*k
    examples=[];acc=[];loss=[];worst=-1
    for i in range(0,len(x),128):
        a,b,t=x[i:i+128],y[i:i+128],p[i:i+128]
        routes,pred,dots,l,r=m.predict(a[:,:4],b[:,:4],a[:,4],i==0)
        if i==0:
            assert np.array_equal(routes[:3],m.predict(a[:3,:4],b[:3,:4],a[:3,4])[0])
        choices=slots[routes]
        acc.append((choices==t[:,None]).all(2))
        e=((pred-b[:,4,None])**2).mean(2)
        loss.append(e)
        for j in [0,int(e[:,0].argmax())]:
            if (i==0 and not examples) or e[j,0]>worst:
                op=m.bank.maps()
                assert np.allclose(pred[j],[a[j,4]@op[u]@op[v] for u,v in routes[j]])
                sample=dict(x=a[j],y=b[j],path=t[j],choices=choices[j],pred=pred[j],dots=dots[j],left=l[j],right=r[j],slots=slots)
                if not examples:examples.append(sample)
                if e[j,0]>worst:
                    worst=e[j,0];examples[1:]=[sample]
    ac=np.concatenate(acc).mean(0);er=np.concatenate(loss).mean(0)
    return dict(valid=valid,accuracy=ac,error=er,examples=examples,counts=audit,passes=dict(aggregate=valid and ac[0]>=.9 and er[0]<=min(.025,.5*er[1]),match=valid and ac[2]>=.95 and er[2]<=.005,search=valid and ac[3]>=.95 and er[3]<=.005))
def main(s):
    small=run(s,4);large=run(s,16)
    return dict(seed=s,small=small,large=large,passes={k:v and large['passes'][k] for k,v in small['passes'].items()})
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([main(s) for s in range(31000,31020)],default=lambda x:x.tolist(),allow_nan=False))
