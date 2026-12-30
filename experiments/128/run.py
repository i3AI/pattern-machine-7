import numpy as np,json
from pathlib import Path
def group(C):
    M=C-C.sum(1,keepdims=True)*C.sum(0)/max(C.sum(),1)
    g=(np.linalg.svd(M,full_matrices=False)[0][:,0]>0).astype(int) if M.any() else np.zeros(len(C),int)
    return g^g[0]
def pool(C,g):
    m=np.zeros((2,4));np.add.at(m,g,C)
    return freq(m)[g]
def freq(C):
    return (C+.5)/(C.sum(1,keepdims=True)+2)
def calc(x,visible):
    a,b,c=x>>2,(x>>1)&1,x&1
    return ((a+b+c)>=2).astype(int) if visible else a^(b&c)
def run(seed):
    r=np.random.default_rng(seed);t=r.permutation([0,0,1,1]);t=t^t[0]
    alias=np.array([np.where(t==k)[0] for k in range(2)])
    flips=r.random(2048)<.15;ind=r.integers(2,size=2051);init=r.integers(2,size=3)
    triples=np.indices((4,4,4)).reshape(3,-1).T;weights=np.array([4,2,1]);real=t[triples]@weights
    out=dict(seed=seed,classes=t)
    for name in ['visible','hidden']:
        Y=calc(real,name=='visible')
        truth=(.15+.7*(Y[:,None]==t))/2
        keys=list(alias[init,ind[:3]]);raw=int(np.array(keys)@[16,4,1]);sent=0
        L=np.zeros((4,4));U=np.zeros((8,4));F=np.zeros((64,4));G=U.copy()
        errors=[];losses=[];ex=[];ok=[]
        for i in range(2048):
            g=group(L);sent=(2*sent+g[raw%4])%8
            u=group(U);f=group(F);h=group(G)
            p=dict(repeat=pool(U,u)[sent],lower=pool(L,g)[raw%4],counts=freq(U)[sent],flat=pool(F,f)[raw],raw=freq(F)[raw],given=pool(G,h)[real[raw]],oracle=truth[raw])
            v=alias[Y[raw]^flips[i],ind[i+3]];keys.append(v)
            errors.append([((q-truth[raw])**2).sum() for q in p.values()]);losses.append([-np.log2(q[v]) for q in p.values()]);ok.append(int((g==t).all()))
            if i in (0,31,127,255,511,1023,1535,2047):ex.append(dict(step=i+1,raw=raw,g=g,sent=sent,u=u[sent],f=f[raw],h=h[real[raw]],pred=p,next=v))
            L[raw%4,v]+=1;U[sent,v]+=1;F[raw,v]+=1;G[real[raw],v]+=1
            raw=(4*raw+v)%64
        g=group(L);code=g[triples]@weights;u=group(U)
        def floor(c):
            avg=np.array([truth[c==x].mean(0) for x in c])
            return ((avg-truth)**2).sum(1).mean()
        probe=dict(repeat=pool(U,u)[code],lower=pool(L,g)[triples[:,2]],counts=freq(U)[code],flat=pool(F,group(F)),raw=freq(F),given=pool(G,group(G))[real],oracle=truth)
        d=dict(keys=keys,examples=ex,code=g,upper=u,flatGroups=group(F),givenGroups=group(G),probe=probe,floor=floor(u[code]),lowerFloor=floor(code),agreement=(g==t).mean(),probeError={k:((v-truth)**2).sum(1).mean() for k,v in probe.items()})
        for label,sl in [('early',slice(256)),('late',slice(1024,None))]:
            d[label]=dict(error=dict(zip(p,np.mean(errors[sl],0))),loss=dict(zip(p,np.mean(losses[sl],0))),correct=np.mean(ok[sl]))
        out[name]=d
    return out
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(3000,3020)],default=lambda a:a.tolist()))
