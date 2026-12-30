from pathlib import Path
import importlib.util,json,numpy as np
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('s439',here.parent/'439/run.py')
prev=importlib.util.module_from_spec(spec);spec.loader.exec_module(prev)
from pm7.integrated.r441.align import describe,learn,align,match,Rule,rows

def visit(r,law,t,n):
    q=prev.orth(r)
    a=r.normal(size=(1+64*n,8));a[1:]*=np.sqrt(.19)
    for i in range(n):
        for k in range(64*i,64*i+64):a[k+1]+=.9*(a[k]@q)
        q=q@law
    a=a@t
    return a[0],a[1:].reshape(n,64,8)

def run(old):
    seed=old['seed'];r=np.random.default_rng([seed,441])
    laws=[prev.orth(np.random.default_rng([seed,438])),prev.orth(r),prev.orth(r)]
    source=[visit(r,a,np.eye(8),96) for a in laws[1:]]
    lib=[np.array(old['w'])[1:]]+[learn(describe(*v)[1]) for v in source]
    t=prev.orth(r);order=r.permutation(3).tolist()
    visits=[visit(r,laws[j],t,64) for j in order[:2]]
    best,fits=match(lib,visits)
    raw,_=match(lib,visits,True)
    def transform(item):
        _,ids,u=item
        return u.T@lib[ids[-1]]@u
    single=align([lib[order[0]]],fits[:1])
    fixed=lib[order[-1]]
    maps=np.stack([transform(best[0]),fixed,transform(raw[0]),single.T@fixed@single,
                   np.zeros((8,8)),np.mean(fits,0),t.T@fixed@t,np.zeros((8,8))])
    start,y=visit(r,laws[order[-1]],t,17)
    x,s=describe(start,y)
    wrong=prev.orth(r)
    bx,bs=describe(start@wrong,y@wrong)
    m=Rule(9,8)
    log=[];examples=[]
    for i in range(1,len(y)):
        maps[4]=m.w[1:]
        pred=x[i]@(s[i-1]@maps)
        broken=bx[i]@(bs[i-1]@maps[0])
        log.append(np.r_[((pred-y[i])**2).mean((1,2)),((broken-y[i]@wrong)**2).mean()])
        if i in (1,2,16):
            examples.append(dict(i=i,x=x[i,0],s=s[i-1],maps=maps.copy(),outputs=pred[:,0],target=y[i,0],
                                 bx=bx[i,0],bs=bs[i-1],broken=broken[0],by=y[i,0]@wrong))
        h=rows(s[i-1]);m.add(h.T@h,h.T@s[i],8)
    a=log[0]
    checks=[best[0][1]==order,a[0]<=1.5*a[6]+.02,*[a[0]<=.70*a[k] for k in (1,5,4,3)]]
    return dict(seed=seed,order=order,library=lib,sensor=t,fits=fits,best=best,raw=raw,log=log,examples=examples,
                checks=checks,passes=all(checks),gain=a[0]<=.9*a[2],viable=a[6]<.4)
if __name__=='__main__':
    out=[run(r) for r in json.loads((here.parent/'439/results.json').read_text())]
    (here/'results.json').write_text(json.dumps(out,default=lambda x:x.tolist(),allow_nan=False))
