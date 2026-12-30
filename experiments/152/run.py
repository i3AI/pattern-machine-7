from pathlib import Path
import numpy as np,json,runpy
here=Path(__file__).resolve().parent
alg=runpy.run_path(str(here.parent/'151/run.py'));cluster,block=alg['cluster'],alg['block']
def cov(ids,L):
    n=np.arange(L);d=abs(n[:,None]-n);m=[(v[:,None]==v).astype(float) for v in (ids//12,ids//4,ids%4)]
    C=[.985**d,2.56*.55**d,np.eye(L)*4]
    return m,C
def full(L):
    ids=np.arange(48);m,C=cov(ids,L)
    H=sum(np.kron(a,b[1:,1:]) for a,b in zip(C,m))+np.eye(47*L)
    d=np.arange(L)+16;b=.985**d[:,None]*m[0][0,1:]+2.56*.55**d[:,None]*m[1][0,1:]
    W=np.linalg.solve(H,b.ravel()).reshape(L,47)
    return W,.985**32+2.56*.55**32-(W*b).sum()
reference={L:full(L) for L in [1,16]}
def run(seed):
    r=np.random.default_rng(seed);ix=r.permutation(48);part=ix//4;device=ix//12;bundle=ix%4
    def process(n,rho):
        a=r.normal(size=(1536,n))
        for j in range(1,len(a)):a[j]=rho*a[j-1]+np.sqrt(1-rho*rho)*a[j]
        return a
    d=process(4,.985)[:,device];p=process(12,.55)[:,part];x=d+1.6*p+r.normal(size=d.shape)+2*r.normal(size=(1536,4))[:,bundle]
    train=x[:1024];first=cluster(train,1);repeat=cluster(train@block(first),16)[first]
    smooth=cluster(np.lib.stride_tricks.sliding_window_view(train,8,axis=0).mean(2),16)
    a=np.arange(15,1008);b=np.arange(1039,1520);truth=.985**16*d[b]+1.6*.55**16*p[b];obs=x[b+16]
    out=dict(seed=seed,device=device,part=part,bundle=bundle,inputs=x[b[:8,None]-np.arange(16)],expected=truth[:8],observed=obs[:8],maps=dict(repeat=repeat,given=device,smooth=smooth),models={})
    def save(key,y,weights,risk=None):
        out['models'][key]=dict(mse=((y-truth)**2).mean(),observed=((y-obs)**2).mean(),outputs=y[:8],weights=weights,risk=risk)
    for name,g in out['maps'].items():
        W=(g[:,None]==g).astype(float);np.fill_diagonal(W,0);W/=np.maximum(W.sum(0),1);avg=x@W
        for L in ([1,16,0] if name!='smooth' else [1,16]):
            history=np.arange(L or 16);U=avg[a[:,None]-history];V=avg[b[:,None]-history]
            if not L:U=U.mean(1,keepdims=True);V=V.mean(1,keepdims=True)
            Y=x[a+16];P=U-U.mean(0);Q=Y-Y.mean(0)
            F=np.linalg.solve(np.einsum('tli,tmi->ilm',P,P)+10*np.eye(P.shape[1]),np.einsum('tli,ti->il',P,Q)[:,:,None])[:,:,0]
            pred=np.einsum('tli,il->ti',V-U.mean(0),F)+Y.mean(0)
            save(name+str(L),pred,F)
            if name=='smooth' or not L:continue
            m,C=cov(ix,L);loss=[];coef=[]
            for j,w in enumerate(W.T):
                H=sum(A*(w@B@w) for A,B in zip(C,m))+np.eye(L)*(w@w)
                f=.985**(16+history)*(w@m[0][:,j])+2.56*.55**(16+history)*(w@m[1][:,j])
                v=np.linalg.solve(H,f) if w.any() else np.zeros(L)
                loss.append(.985**32+2.56*.55**32-v@f);coef.append(v)
            save('pop'+name+str(L),np.einsum('tli,il->ti',V,coef),np.array(coef),np.mean(loss))
    for L,(F,risk) in reference.items():
        pred=np.zeros_like(truth);weights=np.zeros((48,L,48))
        for j in range(48):
            shifted=(((device-device[j])%4)*12+((part-part[j])%3)*4+(bundle-bundle[j])%4)
            order=np.argsort(shifted)[1:];assert j not in order
            weights[j][:,order]=F
        for h in range(L):pred+=x[b-h]@weights[:,h].T
        save('full'+str(L),pred,weights[:1],risk)
    return out
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(5400,5420)],default=lambda a:a.tolist()))
