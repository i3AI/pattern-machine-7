import numpy as np
def private(z,perm):
    idx=np.arange(8);g=np.tile(np.eye(8),(8,6,1,1));h=np.zeros_like(g)
    tables=[{} for _ in idx];log=np.zeros((8,7))
    keys=np.array([np.full(8,6*(8**i-1)//7) for i in range(7)]).T
    prev=z[0]
    for t,x in enumerate(z[:-1]):
        opts=np.zeros((8,8,8));opts[:,:6]=(x[:,None,None]@np.linalg.solve(g,h))[:,:,0]
        opts[:,6]=x;opts[:,7]=2*x-prev
        rows=[[tables[i].setdefault((d,k),np.zeros(8)) for d,k in enumerate(seq)] for i,seq in enumerate(keys)]
        counts=np.array(rows);p=(counts+.125)/(1+counts.sum(-1,keepdims=True))
        w=np.exp(log-log.max(1,keepdims=True));w/=w.sum(1,keepdims=True)
        B=np.einsum('id,ids->is',w,p)
        yield B[idx[:,None],perm],opts[idx[:,None],perm]
        y=z[t+1];winner=((opts-y[:,None])**2).sum(-1).argmin(1)
        m=winner<6;j=idx[m];b=winner[m]
        g[j,b]+=x[m,:,None]*x[m,None,:];h[j,b]+=x[m,:,None]*y[m,None,:]
        log=.99*log+np.log(p[idx,:,winner])
        for i in idx:
            for a in rows[i]:a[winner[i]]+=1
        keys=(8*keys+winner[:,None])%(8**np.arange(7))
        prev=x
def proposals(B,O,T):
    return ((T+.125)/(1+T.sum(-1,keepdims=True)))@O[:,None]
def revise(B,O,seen,vis,T,edge,group,tag,R,S):
    base=np.einsum('ij,ijd->id',B,O)
    win=((O[vis]-seen[:,None])**2).sum(2).argmin(1)
    delta=np.eye(8)[win]-B[vis]
    W=proposals(B,O,T[:,vis])
    change=np.einsum('js,ijsd->ijd',delta,W)
    def avg(m,v):
        w=m[:,vis,None];return (v*w).sum(1)/np.maximum(1,w.sum(1))
    valid=group[:,None]==group[vis];den=np.maximum(valid.sum(1,keepdims=True),1)
    pr=np.einsum('ij,ijk->ik',B[vis],(R[vis]+1/3)/(1+R[vis].sum(2,keepdims=True)))
    oracle=np.einsum('js,ijsd->ijd',np.eye(3)[tag[vis]]-pr,proposals(B,O,S[:,vis]))
    return base+np.stack([avg(edge,change),base*0,avg(edge,np.einsum('js,isd->ijd',delta,O)),avg(edge,seen-base[vis]),change.mean(1),avg(edge,np.einsum('js,ijsd->ijd',np.roll(delta,1,0),W)),(change*valid[...,None]).sum(1)/den,(oracle*valid[...,None]).sum(1)/den])
def issue(z,perm,order,groups,tags):
    T=np.zeros((8,8,8,8));R=np.zeros((8,8,3));S=np.zeros((8,8,3,8));risk=np.zeros((8,8));i=np.arange(8)
    for t,(B,O) in enumerate(private(z,perm)):
        edge=np.zeros((8,8),bool);edge[i[:,None],np.argsort(risk+np.eye(8)*1e15,kind='stable')[:,:3]]=True
        vis=order[t,:4];y=z[t+1];tag=tags[t]
        p=revise(B,O,y[vis],vis,T,edge,groups[t],tag,R,S)
        yield p,B,O,edge,T
        win=((O-y[:,None])**2).sum(2).argmin(1)
        err=np.einsum('ij,ijd->id',B,O)-y
        pred=err[:,None]+np.einsum('js,ijsd->ijd',np.eye(8)[win]-B,proposals(B,O,T))
        risk=.95*risk+(pred**2).sum(-1)
        T=T*.98;R=R*.98;S=S*.98
        T[i[:,None],i,win,win[:,None]]+=1
        R[i,win,tag]+=1
        S[i[:,None],i,tag,win[:,None]]+=1
