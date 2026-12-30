from pathlib import Path
import numpy as np, json, runpy
here=Path(__file__).resolve().parent
src=here.parent/'223'
a=runpy.run_path(str(src/'run.py'))
def restored(z,m,f):
    idx=np.flatnonzero(m);p=np.full(len(idx),1/256);b=p.copy();rows=0
    for h in range(4):
        start=np.searchsorted(idx,h);pos=idx[start:];keys=np.zeros(len(pos),np.int64)
        for j in range(h,0,-1):keys=keys*256+z[pos-j]
        rows+=len(np.unique(keys))
        hits=a['before'](keys,z[pos]);total=a['before'](keys,0)
        mult=len(z)+1
        vals=np.sort((keys*256+z[pos])*mult+pos)
        q=(keys*256+f[pos])*mult
        skips=np.searchsorted(vals,q+pos)-np.searchsorted(vals,q)
        p[start:]=(hits+4*p[start:])/(total+4)
        b[start:]=(skips+4*b[start:])/(total+4)
    from collections import defaultdict,Counter
    D=defaultdict(Counter)
    for i,t in enumerate(idx[:2000]):
        P=np.full(256,1/256)
        for j in range(min(t,3)+1):
            c=D[tuple(z[t-j:t])];P*=4
            for k,v in c.items():P[k]+=v
            P/=sum(c.values())+4;c[z[t]]+=1
        assert abs(P[z[t]]-p[i])+abs(P[f[t]]-b[i])<1e-12
    return p/(1-b),rows
def run(z,old):
    f,h,m=a['detect'](z);v=z[m];idx=np.arange(len(v))
    p,_,ns,_=a['suffix'](z,3);o=a['queried'](z,np.arange(len(z)),f)
    u,_,nu,_=a['suffix'](v,3)
    event=u/(1-a['queried'](v,idx,f[m]))
    raw,nr=restored(z,m,f)
    out=[];l=len(z)-sum(x['length'] for x in old)
    for x in old:
        r=l+x['length'];sl=slice(l,r);pick=slice(l+30,l+50)
        d={k:x[k] for k in ['seed','first','length','fraction','marks','history']}
        d.update(usual=f[pick],models={},contexts=[ns,nu,nr],eventHistory=[v[max(0,i-3):i] for i in (np.cumsum(m)-m)[pick]])
        for name,g,q in [('short',1-o,p[m]/(1-o[m])),('two',h,event),('rawTiming',1-o,event),('rawIdentity',h,p[m]/(1-o[m])),('restore',1-o,raw)]:
            timing=np.where(m,g,1-g);identity=np.ones(len(z));identity[m]=q
            t=-np.log2(timing[sl]).mean();b=-np.log2(identity[sl]).mean()
            d['models'][name]=dict(timing=t,identity=b,loss=t+b,p=(timing*identity)[pick],gate=g[pick],q=identity[pick])
            if name in x['models']:assert abs(t+b-x['models'][name]['loss'])<1e-8
        out.append(d);l=r
    return out
z=np.frombuffer((src/'corpus.txt').read_bytes(),np.uint8).astype(np.int64)
old=json.loads((src/'results.json').read_text());rows=run(z,old)
rng=np.random.default_rng(12500);j=0
for n in json.loads((src/'lengths.json').read_text()):
    rng.shuffle(z[j:j+n]);j+=n+1
for x,y in zip(rows,run(z,[d['control'] for d in old])):x['control']=y
(here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
