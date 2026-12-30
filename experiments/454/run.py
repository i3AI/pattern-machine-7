from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s453',here.parent/'453/run.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
def pairs(domain,lead):
    r=np.random.default_rng([454,domain,lead]);n=64-lead
    for start in range(4096,7168,64):
        origins=np.arange(start,start+n)
        other=np.roll(origins,r.integers(16,n-15))
        yield origins,np.column_stack([origins,other])+lead,r.integers(2,size=n)
def unit(a):
    return a/np.maximum(np.linalg.norm(a,axis=-1,keepdims=True),1e-12)
def run(domain,shuffle):
    y=old.data(domain)[old.order(domain,shuffle)]
    f=old.features(y);z=old.encode(f)
    results=[];examples=[]
    for lead in (1,4):
        src=slice(2048,4096-lead)
        targets=old.scale(f['Joint'],f['Joint'][2048+lead:4096])
        preds={'Chance':np.zeros_like(targets),'Persist':targets}
        for name,v in z.items():
            x=old.scale(v,v[src]);preds[name]=x@old.fit(x[src],targets[2048+lead:4096])
        names=list(preds)
        logs=[]
        for h,(idx,candidates,side) in enumerate(pairs(domain,lead)):
            candidates=candidates[np.arange(len(side))[:,None],side[:,None]^np.arange(2)]
            p=np.stack([v[idx] for v in preds.values()],axis=1)
            t=targets[candidates]
            scores=unit(p)@unit(t).transpose(0,2,1)
            margin=(scores[:,:,1]-scores[:,:,0])*(2*side[:,None]-1)
            logs.append(np.where(margin==0,.5,margin>0))
            if h%6==0:
                i=idx[0]
                examples.append(dict(i=i,lead=lead,side=side[0],choices=candidates[0],scores=scores[0],pred=p[0],target=t[0],
                                     codes=[np.zeros(1),targets[i],*[v[i] for v in z.values()]],block=y[i]))
        results.append(np.stack(logs).reshape(8,-1,len(names)))
    return dict(domain=domain,shuffle=shuffle,names=names,logs=results,examples=examples)
if __name__=='__main__':
    out=[]
    for d in (0,1):
        a,b=[run(d,k) for k in (False,True)]
        acc=np.stack([v.mean(1) for v in a['logs']])
        ctrl=np.stack([v.mean((0,1)) for v in b['logs']])
        good=(acc.mean(1)>=.60)&((acc>=.575).sum(1)>=6)&(ctrl<=.55)
        a.update(good=good,acc=acc.mean(1),control=ctrl,near=bool(good[0,2:10].any()),far=bool(good[1,2:10].any()))
        out.extend([a,b])
    (here/'results.json').write_text(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))
