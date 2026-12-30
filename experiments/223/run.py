from pathlib import Path
import numpy as np,json
here=Path(__file__).resolve().parent
def before(keys,values):
    # Number of prior occurrences of the actual (context, byte) pair.
    v=keys*256+values;order=np.argsort(v,kind='stable');sort=v[order];ix=np.arange(len(v))
    prev=np.empty_like(ix);prev[order]=ix-np.maximum.accumulate(np.where(np.r_[True,sort[1:]!=sort[:-1]],ix,0))
    return prev
def suffix(z,L):
    n=len(z);keys=np.zeros(n,np.int64);p=np.full(n,1/256);num=0
    for h in range(L+1):
        if h:keys=np.unique(keys[1:]*256+z[:n-h],return_inverse=True)[1]
        hits=before(keys,z[h:]);tot=before(keys,0)
        p[h:]=(hits+4*p[h:])/(tot+4);num+=keys.max()+1
        if h==3:short=p.copy();size=num
    return short,p,size,num
def detect(z):
    n=len(z);f=np.zeros(n,int);haz=np.zeros(n);counts=np.zeros((256,256),int)
    top=[0]*256;last=0;total=[0]*256;events=[0]*256
    for i,v in enumerate(z.tolist()):
        k=top[last];f[i]=k;haz[i]=(events[last]+1)/(total[last]+2)
        total[last]+=1;events[last]+=int(v!=k or i==0);counts[last,v]+=1
        if counts[last,v]>counts[last,k] or (counts[last,v]==counts[last,k] and v<k):top[last]=v
        last=v
    mask=z!=f;mask[0]=True
    return f,haz,mask
def queried(z,positions,wanted,L=3):
    # Count a requested byte at an arbitrary prediction point, excluding the current tick.
    p=np.full(len(wanted),1/256)
    for h in range(L+1):
        ok=positions>=h;pos=positions[ok];prefix=np.zeros(len(z)+1,np.int64)
        for j in range(h):prefix[h:]=prefix[h:]*256+z[j:len(z)-h+j+1]
        def count(include):
            mult=len(z)+2
            v=(prefix[h:-1]*256+(z[h:] if include else 0))*mult+np.arange(h,len(z))
            q=(prefix[pos]*256+(wanted[ok] if include else 0))*mult
            v.sort()
            return np.searchsorted(v,q+pos)-np.searchsorted(v,q)
        p[ok]=(count(True)+4*p[ok])/(count(False)+4)
    return p
def score(z):
    short,long,ns,nl=suffix(z,24)
    f,h,m=detect(z);v=z[m];g,j,d=detect(v);w=v[d]
    pos=np.cumsum(m)-m;pos2=np.cumsum(d)-d
    def subquery(wanted):
        idx=pos[m]
        usual=g[idx];t=pos2[idx]
        a=queried(w,t,wanted);b=queried(w,t,usual)
        return np.where(wanted==usual,1-j[idx],j[idx]*a/(1-b))
    two=1-h;three=1-h
    two[m]=h[m]*queried(v,pos[m],z[m])/(1-queried(v,pos[m],f[m]))
    three[m]=h[m]*subquery(z[m])/(1-subquery(f[m]))
    for P in [two,three]:P[0]=1/256
    rare=np.zeros(len(z),bool);rare[m]=d
    nv=suffix(v,3)[2];nw=suffix(w,3)[2]
    return dict(short=short,long=long,two=two,three=three),m,rare,dict(short=ns,long=nl,two=nv+256,three=nw+512)
def run(docs,shuffle):
    r=np.random.default_rng(12500);z=np.concatenate([np.r_[r.permutation(v) if shuffle else v,10] for v in docs])[:-1].astype(np.int64)
    ends=np.cumsum([len(v)+1 for v in docs]);ends[-1]-=1;P,m,rare,rows=score(z)
    assert (z[m][0]==z[0])
    bounds=ends[119::10];out=[]
    for i,(l,h) in enumerate(zip(bounds[:-1],bounds[1:])):
        pick=np.arange(l+30,l+50);data=dict(seed=i+1,first=121+i*10,length=h-l,models={},fraction=m[l:h].mean(),second=rare[l:h].mean(),marks=m[pick],rare=rare[pick],history=z[l:l+50],ticks=len(z))
        for k,v in P.items():
            loss=-np.log2(v[l:h]);data['models'][k]=dict(loss=loss.mean(),marked=loss[m[l:h]].mean(),bits=loss.sum(),p=v[pick],rows=rows[k],updates=int(m.sum()+(rare.sum() if k=='three' else 0)) if k in ['two','three'] else 0)
        out.append(data)
    return out
if __name__=='__main__':
    z=np.frombuffer((here/'corpus.txt').read_bytes(),np.uint8);docs=[];j=0
    for n in json.loads((here/'lengths.json').read_text()):docs.append(z[j:j+n]);j+=n+1
    assert j==len(z)+1
    rows=run(docs,False);control=run(docs,True)
    for x,y in zip(rows,control):x['control']=y
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
