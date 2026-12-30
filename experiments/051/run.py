from pathlib import Path
import json,importlib.util
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'050/run.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
P=np.vstack([m.P[:3],1-m.P[:3]])
def inputs(x,a,j):
    v=P[j,x]
    return ((a*2+np.roll(v,1))*2+v)*2+np.roll(v,-1)
def probs(c,x,a,j):
    u=c[inputs(x,a,j)]
    return u/u.sum(1,keepdims=True)
def world(seed,change,invert):
    rng=np.random.default_rng(seed)
    order=rng.permutation(3)
    z=rng.integers(2,size=32)
    side=rng.choice([-1,1])
    if invert:order[1]+=3
    render=np.array([[np.flatnonzero(p==j) for j in range(2)] for p in P])
    x=render[order[0],z,rng.integers(2,size=32)]
    names=['reuse','reset','carry','align','informed']
    counts={n:m.blank(0) for n in names}
    buffer=[]
    current={n:0 for n in names}
    values={n:[] for n in names}
    demos=[];decisions=[]
    for step in range(384):
        a=int(rng.integers(2))
        j,k=map(int,(order[step//128],order[min(2,(step+1)//128)]))
        current['informed']=j
        if j!=k and change:counts['informed']=m.blank(0)
        q={n:probs(counts[n],x,a,i)[:,P[k if n=='informed' else i]]/2 for n,i in current.items()}
        direction=-side if change and 127<=step<255 else side
        z=np.roll(z,direction)^(z&np.roll(z,-direction))^a
        y=render[k,z,rng.integers(2,size=32)]
        truth=(P[k][None,:]==z[:,None])*.5
        actual=np.eye(4)[y]
        for n,p in q.items():
            assert np.allclose(p.sum(1),1)
            values[n].append([((p-truth)**2).sum(1).mean()/2,((p-actual)**2).sum(1).mean()/2,float(current[n]==j)])
        if step in [0,63,126,127,128,129,130,131,134,191,254,255,256,257,258,259,262,383]:
            demos.append(dict(step=step,x=x.tolist(),y=y.tolist(),a=a,j=j,k=k,choice=current['reuse'],truth=truth[:4].tolist(),
                pred={n:p[:4].round(6).tolist() for n,p in q.items()}))
        buffer=(buffer+[(x,a,y)])[-2:]
        new=m.choose(buffer)
        if new!=current['reset']:
            current['carry']=current['reset']=new
            counts['reset']=m.blank(0)
            for n in ['reuse','align']:
                errors=[int((probs(counts[n],x,a,h).argmax(1)!=P[h,y]).sum()) for h in [new,new+3]]
                erase=n=='reuse' and min(errors)>3.2
                current[n]=new if erase else new+3*int(np.argmin(errors))
                if erase:counts[n]=m.blank(0)
                decisions.append(dict(model=n,step=step,j=j,k=k,selected=current[n],errors=errors,erase=erase))
        for n,h in current.items():
            np.add.at(counts[n],(inputs(x,a,h),P[k if n=='informed' else h,y]),1)
        x=y
    metrics={}
    for n,d in values.items():
        v=np.array(d)
        windows=[v[:8],v[63:127],v[127:135],v[191:255],v[255:263],v[320:384]]
        metrics[n]=dict(windows=[w.mean(0).tolist() for w in windows],early=np.concatenate(windows[2::2]).mean(0).tolist(),
            late=np.concatenate(windows[3::2]).mean(0).tolist(),trace=v[:,0].round(6).tolist())
    return dict(order=order.tolist(),metrics=metrics,examples=demos,decisions=decisions)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,stable=world(i,False,True),change=world(i,True,True),plain=world(i,False,False)) for i in range(980,1000)]))
