from pathlib import Path
import runpy,numpy as np,json
prev=runpy.run_path(str(Path(__file__).resolve().parents[1]/'225/run.py'))
fit,modes=prev['fit'],prev['modes']
def run(seed):
    rng=np.random.default_rng(seed);n=144;I=np.eye(n);A=.995*I
    for i in range(n):
        for j in [i+1,i+12]:
            if j>=n or (j==i+1 and j%12==0):continue
            d=rng.uniform(.06,.14);A[i,j]=A[j,i]=d;A[i,i]-=d;A[j,j]-=d
    assert np.allclose(A.sum(1),.995)
    e,U=modes(A);T=np.linalg.matrix_power(A,32)
    x=rng.normal(size=(4096,n));x[1:]=x[1:]@np.linalg.cholesky(I-A@A).T
    for i in range(1,len(x)):x[i]+=x[i-1]@A
    groups=np.arange(n).reshape(4,3,4,3).transpose(0,2,1,3).reshape(16,9)
    L=np.zeros((n,16));H=L.copy();P=L.copy();J=L.copy()
    for k,g in enumerate(groups):
        b,_,w=fit(x[:,g],1,1)
        L[g,k]=b[:,0];H[g,k]=w[0];P[g,k]=1/3
        u=rng.normal(size=9);J[g,k]=u/np.linalg.norm(u)
    methods={}
    for name,F,G in [('repeat',L,H),('pool',P,P),('random',J,J),('direct',I,I)]:
        b,l,w=fit(x@F,32,6)
        methods[name]=F@b,(F@b*l)@w@G.T
    B=np.zeros_like(A);width=[]
    for i in range(n):
        ix=np.flatnonzero(A[i]);width.append(len(ix))
        Z=x[:-1,ix];Z=Z-Z.mean(0)
        B[ix,i]=np.linalg.solve(Z.T@Z,Z.T@(x[1:,i]-x[1:,i].mean()))
    methods['local']=I,np.linalg.matrix_power(B,32)
    for name,F in [('reference',I),('tile',P)]:
        l,V=modes(F.T@T@F);h=F@V[:,:6]
        methods[name]=h,(h*l[:6])@h.T
    i,j=np.triu_indices(n,1);best=np.maximum(T[i],T[j])
    row=dict(seed=seed,truth=T,models={},lower=L,edges=sum(width))
    for name,(F,R) in methods.items():
        basis=np.linalg.qr(F)[0]
        regret=best-np.where(R[i]>=R[j],T[i],T[j])
        shapes=dict(repeat=[9]*16+[16],pool=[16],random=[16],direct=[n],local=width).get(name,[])
        row['models'][name]=dict(pred=R,err=np.sum((R-T)**2)/np.sum(T*T),regret=regret.mean(),overlap=np.sum((basis.T@U[:,:6])**2)/6,moments=sum(d*d for d in shapes),solve=sum(d**3 for d in shapes),code=F if name!='local' else [])
    assert row['models']['tile']['err']<=row['models']['pool']['err']+1e-10
    assert abs(row['models']['reference']['err']-sum(e[6:]**64)/sum(e**64))<1e-10
    return row
if __name__=='__main__':
    Path(__file__).with_name('results.json').write_text(json.dumps([run(i) for i in range(12700,12720)],default=lambda x:x.tolist(),allow_nan=False))
