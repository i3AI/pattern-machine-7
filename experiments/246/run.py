from pathlib import Path
import numpy as np,json,runpy,tempfile
here=Path(__file__).resolve().parent
p=runpy.run_path(str(here.parent/'245/run.py'));a=p['a'];b=a['a']
reduce,entropy=a['reduce'],a['entropy']
def optimum(w,j,g,count=4):
    u,v=reduce(w,j,g);idx=np.flatnonzero(u>0);ix=idx[np.argsort(v[idx]/u[idx],kind='stable')]
    n=len(ix);W=np.r_[0,np.cumsum(u[ix])];V=np.r_[0,np.cumsum(v[ix])]
    width=np.maximum(W[None,:]-W[:,None],0);mass=np.clip(V[None,:]-V[:,None],0,width)
    cost=entropy(width,mass);cost[np.tril_indices(n+1)]=np.inf
    dp=np.full(n+1,np.inf);dp[0]=0;prev=[]
    for h in range(min(n,count)):
        C=dp[:,None]+cost;prev.append(C.argmin(0));dp=C.min(0)
    stop=n;labels=np.zeros(len(u),int)
    for k in reversed(range(len(prev))):
        start=prev[k][stop];labels[ix[start:stop]]=k;stop=start
    assert stop==0
    U,V=reduce(w,j,labels[g]);assert abs(entropy(U,np.minimum(U,V)).sum()-dp[n])<1e-10
    return labels[g]

def local(w,j,x,c,solve):
    W=np.bincount(x*16+c,weights=w,minlength=256).reshape(16,16)
    V=np.bincount(x*16+c,weights=j,minlength=256).reshape(16,16)
    m,loss=solve(p['costs'](W,V))
    U,Y=reduce(w,j,16*m[x]+c)
    assert abs(entropy(U,np.minimum(U,Y)).sum()-loss)<1e-9
    return m,loss
def run(seed,solve):
    z=next(v for k,v in b['streams'](seed) if k=='cycle');x,v,y=b['words'](z[:12288]);q,_,cal=b['words'](z[12288:16384]);t,_,truth=b['words'](z[16384:])
    w=np.bincount(x,minlength=256)/len(x);j=np.bincount(x,weights=y[:,0],minlength=256)/len(x)
    I=np.arange(256);o=I//16;r=I%16
    old,_=local(w,j,o,r,solve);g=old[o]
    m,_=local(w,j,r,g,solve)
    recent=np.zeros((4,16),int)
    for h in range(4):
        sel=g==h
        if w[sel].sum()>0:
            u=optimum(w[sel],j[sel],r[sel])
            for k in np.unique(r[sel]):recent[h,k]=u[r[sel]==k][0]
    low,_=b['fit'](x%16,v,16)
    simple=np.bincount(r,weights=w,minlength=16);mass=np.bincount(r,weights=j,minlength=16)
    first=optimum(simple,mass,np.arange(16))
    G=dict(context=g*4+recent[g,r],independent=g*4+m[r],shared=low[o]*4+low[r],recent=r,pairOnly=first[o]*4+first[r],direct=optimum(w,j,I,16),last=g)
    W,J=a['process'](seed);_,bound=local(W,J[:,0],r,o,solve)
    models={}
    for k,l in [*G.items(),('suffix',None)]:
        if l is not None:assert l.max()<16
        out=b['score'](q,cal,t,truth,l,8)
        prob=np.full((256,2),.5)
        for code in ([l] if l is not None else [I%2**j for j in range(9)]):
            n=np.bincount(code[q],minlength=code.max()+1)
            hits=np.column_stack([np.bincount(code[q],weights=u,minlength=len(n)) for u in cal.T])
            prob=(hits[code]+(4*prob if l is None else .5))/(n[code,None]+(4 if l is None else 1))
        assert np.allclose(prob[t[:16]],out['prob'])
        out['population']=(-J*np.log2(prob)-(W[:,None]-J)*np.log2(1-prob)).sum(0)
        models[k]=out
    assert models['independent']['population'][0]>=bound-1e-10
    s={k:d['bits'] for k,d in models.items()};u=s['context']
    return dict(seed=seed,models=models,inputs=t[:16],truth=truth[:16],older=old,independent=m,recent=recent,bound=bound,beats=bool(models['context']['population'][0]<bound),passed=bool(u[0]+.02<=s['independent'][0] and u[0]+.03<=min(s['recent'][0],s['shared'][0]) and u[0]<=s['direct'][0]+.02),transfer=bool(u[1]<=s['independent'][1]+.01 and u[1]+.01<=s['recent'][1]))
if __name__=='__main__':
    with tempfile.TemporaryDirectory() as path:
        solve=p['solver'](path)
        rows=[run(i,solve) for i in range(14600,14620)]
        (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))

