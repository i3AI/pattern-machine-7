import importlib.util,json
from pathlib import Path
import numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'044/run.py')
m=importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
P=m.P;F=m.first
D=np.stack([p[f] for f in F for p in P])
def ids(v,a,n):
    return ((a[...,None]*n+np.roll(v,1,axis=-1))*n+v)*n+np.roll(v,-1,axis=-1)
def score(x,a,y,maps):
    n=maps.max()+1
    rows=2*n**3
    ix=ids(maps[:,x],a,n)
    target=maps[:,y]
    u=ix+np.arange(len(maps))[:,None,None]*rows
    counts=np.bincount((u*n+target).ravel(),minlength=len(maps)*rows*n).reshape(len(maps),rows,n)
    quality=((counts**2).sum(2)/np.maximum(counts.sum(2),1)).sum(1)
    return quality
def world(seed,both):
    trap=True
    trial=np.random.default_rng(seed+5000)
    cursor=0
    rng=np.random.default_rng(seed)
    order=rng.permutation(3);g=int(rng.integers(3))
    other=(g+1)%3
    inv=np.argsort(2*P[g]+P[other])
    display=np.array([np.argsort(2*P[j]+P[(j+1)%3]) for j in range(3)])
    spare=rng.integers(2,size=128)
    distract=np.stack([rng.permutation(4) for _ in range(32)])
    z=rng.integers(2,size=32);u=rng.integers(2,size=32);v=rng.integers(4,size=32)
    def draw(h,r,d):return 4*display[h,2*(r//2)+d//2]+display[h,2*(r%2)+d%2]
    r=inv[2*z+u]
    x=draw(order[0],r,v)
    assert np.array_equal(F[order[0],x],r)
    models=['keep','feedback','direct','random','sweep']
    selected=dict.fromkeys(models,0)
    blank=lambda:np.full((16,2),.5)
    tables={k:blank() for k in models}
    vals={k:[] for k in models}
    initial=g
    demos=[];buf=[]
    for step in range(288):
        h=int(order[step//96])
        a=rng.integers(2,size=())
        true=3*h+g

        pred={}
        for k,j in selected.items():
            c=tables[k][ids(D[j,x],a,2)]
            pred[k]=c[:,1]/c.sum(1)
        nz=np.roll(z,1)^(z&np.roll(z,-1))^a
        random_spare=rng.integers(2,size=32)
        random_show=rng.integers(4,size=32)
        nu=random_spare if trap else spare[ids(r,a,4)]
        nv=distract[16*a+4*np.roll(v,1)+np.roll(v,-1),v] if trap else random_show
        ng=(initial+min(2,(step+1)//96))%3 if both else initial
        inv=np.argsort(2*P[ng]+P[(ng+1)%3])
        nr=inv[2*nz+nu]
        hn=int(order[min(2,(step+1)//96)])
        y=draw(hn,nr,nv)
        assert np.array_equal(D[3*hn+ng,y],nz)
        for k,j in selected.items():
            vals[k].append([((pred[k]-nz)**2).mean(),float(j==true),float(j//3==h),float(j%3==g)])
        if step in [0,63,94,95,96,97,98,99,100,101,143,190,191,192,193,194,195,196,197,239,287]:
            demos.append(dict(step=step,x=x.tolist(),a=int(a),actual=nz.tolist(),first=r.tolist(),signal=z.tolist(),choice=dict(selected,informed=true),
                codes={k:D[j,x].tolist() for k,j in selected.items()},middle=F[selected["keep"]//3,x].tolist(),pred={k:p.round(5).tolist() for k,p in pred.items()}))
        buf=(buf+[(x,a,y)])[-4:]
        bx,ba,by=map(np.stack,zip(*buf))
        f=int(score(bx,ba,by,F).argmax())
        b=int(score(F[f,bx],ba,F[f,by],P).argmax())
        # Share the nine scores across comparisons. Limited searches inspect only their own five.
        scores=score(bx,ba,by,D)
        def best(candidates):
            return int(max(candidates,key=lambda j:(scores[j],-j)))
        col=selected['feedback']%3
        firstset=list(range(col,9,3))
        lower=best(firstset)//3
        secondset=[lower*3+i for i in range(3) if i!=col]
        rand=selected['random']
        sampled=[rand]+trial.choice(np.delete(np.arange(9),rand),4,replace=False).tolist()
        sweep=[selected['sweep']]
        while len(sweep)<5:
            if cursor not in sweep:sweep.append(cursor)
            cursor=(cursor+1)%9
        assert len(set(firstset+secondset))==len(set(sampled))==len(set(sweep))==5
        selected=dict(keep=f*3+b,feedback=best(firstset+secondset),random=best(sampled),sweep=best(sweep),direct=int(scores.argmax()))
        for k,j in selected.items():
            np.add.at(tables[k],(ids(D[j,x],a,2),D[j,y]),1)
        g=ng
        x,z,r,v=y,nz,nr,nv
    stats={}
    for k,t in vals.items():
        V=np.array(t)
        stats[k]=dict(early=np.r_[V[95:103],V[191:199]].mean(0).tolist(),late=np.r_[V[143:191],V[240:288]].mean(0).tolist(),trace=V[:,0].round(6).tolist())
    return dict(order=order.tolist(),upper=initial,stats=stats,examples=demos)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,fixed=world(i,False),both=world(i,True)) for i in range(1040,1060)]))
