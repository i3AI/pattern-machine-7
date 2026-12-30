from pm7.integrated.r582.route import route,fit,basis,with_bias,np
from pm7.integrated.r560.project import solve
def snapshot(x,t,j):
    b=x[t-512:t];L=fit(with_bias(b[:,:56]),b[:,56:])
    P=basis(L[:-1]);M=fit(with_bias(b[:-j,56:]@P),b[j:,56:])
    return L,P,M,j
def apply(x,t,s):
    L,P,M,j=s
    v=with_bias(x[t:t+32,:56]);z=with_bias(x[t-j:t-j+32,56:]@P)
    return .75*(v@L).clip(0,1)+.25*(z@M).clip(0,1)
def recall(x):
    mem={};old={};risk={0:[]}
    v=with_bias(x[:96,:56]);G=v.T@v;H=v.T@x[:96,56:]
    for t,l,b,j,_,_ in route(x):
        if t in [768,1792]:old[t]=snapshot(x,t,j+1)
        if t>=768 and t%384==0:
            if len(mem)==16:
                first=min(mem);del mem[first],risk[first]
            mem[t]=snapshot(x,t,j+1);risk[t]=[]
        candidates={0:.75*l+.25*b[:,j]}
        candidates.update({a:apply(x,t,s) for a,s in mem.items() if a<t})
        eligible=[0]+[a for a in candidates if a and len(risk[a])==2]
        win=min(eligible,key=lambda a:sum(risk[a]))
        oid=768+(t//1024%2)*1024
        oracle=apply(x,t,old[oid]) if t>=2048 else candidates[0]
        v=with_bias(x[t:t+32,:56])
        out=np.stack([candidates[win],candidates[0],oracle,np.mean([candidates[a] for a in eligible],0),l,(v@solve(G,H)).clip(0,1)],1)
        yield t,out,win,j+1,[(a,mem[a][3] if a else j+1,np.mean(risk[a]) if risk[a] else 0,candidates[a]) for a in eligible],old[oid][3] if t>=2048 else j+1
        y=x[t:t+32,56:]
        for a,p in candidates.items():risk[a]=(risk[a]+[float(np.mean((p-y)**2))])[-2:]
        G+=v.T@v;H+=v.T@y
