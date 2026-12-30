from pathlib import Path
import numpy as np,json,importlib.util
here=Path(__file__).resolve().parent
spec=importlib.util.spec_from_file_location('m',here.parent/'071/run.py')
m=importlib.util.module_from_spec(spec);spec.loader.exec_module(m)
N,V,L=m.N,m.V,m.L
def world(seed,d,control=False):
    rng=np.random.default_rng(seed+10000*d)
    key=int(rng.integers(2**d));words=rng.choice(8,2,replace=False)
    prev=int(rng.integers(8));z=0
    bits=np.zeros(L+32,int);prob=np.full(len(bits),.5)
    for i,u in enumerate(rng.random(len(bits))):
        event=z==key
        if event and not control:prob[i]=.85 if prev in words else .25
        b=bits[i]=int(u<prob[i]);z=(2*z+b)%2**d
        if event:prev=(2*prev+b)%8
    y=bits[32:];h=m.history(bits,8)[32:];p=prob[32:]
    event=h%2**d==key
    model=m.fit(h[:N],y[:N]);leaves=model[0]
    base=np.zeros(L);base[N:]=m.run(model,h[N:],y[N:])
    terminal=set();nodes=set()
    for k in np.unique(leaves):
        u=np.where(leaves==k)[0];depth=8-int(np.log2(len(u)))
        assert np.array_equal(u,np.arange(u[0],256,2**depth))
        terminal.add((depth,int(u[0])))
        for j in range(depth+1):nodes.add((j,int(u[0])%2**j))
    menus=dict(terminal=terminal,nodes=nodes,search={(j,v) for j in range(6) for v in range(2**j)})
    cache={}
    for a,b in sorted(nodes|menus['search']):
        ix=np.where(h%2**a==b)[0];n=int((ix<N).sum())
        if n<32:continue
        u=y[ix];hh=m.history(u,8)
        mod=m.fit(hh[8:n],u[8:n])
        q=m.run(mod,hh[n:],u[n:])
        cnt=np.bincount(hh[3:n]%8,minlength=8)
        on=np.bincount(hh[3:n]%8,weights=u[3:n],minlength=8)
        table=((on+.5)/(cnt+1))[hh[n:]%8]
        ii=ix[n:];v=ii<V
        for name,r in [('tree',q),('table',table)]:
            gain=float((((base[ii]-u[n:])**2-(r-u[n:])**2)[v]).sum())
            cache[(a,b),name]=(gain,ii,r)
    test=np.arange(L)>=V;opp=test&event;demo=np.r_[np.where(opp)[0][:5],V,V+1]
    def score(choice=None,method='tree'):
        forecast=base.copy();active=np.zeros(L,bool)
        gain=0
        if choice is not None:
            gain,ii,r=cache[choice,method]
            forecast[ii]=r;active[ii]=True
        return dict(error=((forecast[test]-y[test])**2).mean(),distance=((forecast[opp]-p[opp])**2).mean(),
            precision=float((active&opp).sum()/max(1,(test&active).sum())),recall=float((active&opp).sum()/opp.sum()),
            choice=choice,exact=int(choice==(d,key)),gain=gain,samples=forecast[demo].round(6).tolist())
    models=dict(first=score(),given=score((d,key)))
    for name,menu in menus.items():
        for method in ['tree','table']:
            choice=max((k for k in sorted(menu) if (k,method) in cache),key=lambda k:cache[k,method][0],default=None)
            if choice is not None and cache[choice,method][0]<2:choice=None
            models[name+('Table' if method=='table' else '')]=score(choice,method)
    return dict(models=models,key=[d,key],words=words.tolist(),counts={k:len(v) for k,v in menus.items()},
        available=int((d,key) in nodes),terminal=int((d,key) in terminal),
        examples=[dict(input=y[i-256:i].tolist(),actual=int(y[i]),prob=p[i],tick=int(i),
            history={k:y[:i][h[:i]%2**q['choice'][0]==q['choice'][1]][-8:].tolist() if q['choice'] else [] for k,q in models.items()}) for i in demo])
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([dict(seed=i,runs=[world(i,d) for d in (2,4,5)]+[world(i,4,True)]) for i in range(1400,1420)]))
