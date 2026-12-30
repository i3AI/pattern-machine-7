import sys,json,numpy as np
from pathlib import Path
from source import world,Hierarchy,Ridge
from pm7.graph_v1 import Router,Graph
from pm7.actionspace_v1 import space,project
here=Path(__file__).resolve().parent

def stream(seed,separate):
    cmd,obs,a,state,latent,q,w=world(seed,separate)
    net=Hierarchy();router=Router(8);rng=np.random.default_rng([seed,388])
    order=rng.permutation(8);initial=[]
    readers=[[Ridge(k) for k in [4]*5+[2]] for j in range(2)]
    logs=[];examples=[]
    for b in range(128):
        sl=slice(b*512,(b+1)*512)
        _,z,_,f=net.observe(cmd[:,sl],obs[:,sl])
        z=z[:,order]
        if b<16:
            initial.append(z);continue
        if b==16:
            start=np.vstack(initial)
            found=space(start,a[:1024])
            scrambled=space(start,rng.permutation(a[:1024]))
            sign=np.sign((start*latent[:1024,order]).sum(0))
            def reference(k):
                u=np.zeros((8,4));u[:4,:2]=q[:,k:k+2];u[4:,2:]=w[:,k:k+2]
                return u[order]*sign[:,None]
            bases=[found,scrambled,reference(0)]
            overlap=[[np.sum((u.T@reference(k))**2)/4 for k in (0,2*int(separate))] for u in bases]
            pairs=np.where((order[router.i]<4)!=(order[router.j]<4))[0]
            graphs=[Graph(np.arange(10)) for _ in bases]+[Graph(np.arange(28)),Graph(pairs)]
        v=router.products(z)
        products=[project(z,u) for u in bases]+[v,v]
        codes=[g.observe(p) for g,p in zip(graphs,products)]+[z[:,:0]]
        if b<32:continue
        t=np.arange(64*b,64*b+63)
        design=[np.column_stack([np.ones(63),a[t],u[:-1]]) for u in codes]
        out=np.stack([np.column_stack([x@r.w for x,r in zip(design,bank)]) for bank in readers],1)
        y=state[t+1];loss=(out-y[:,:,None])**2
        logs.append(dict(b=b,score=loss.mean(0)))
        if b in [56,79,94,96,110,127]:
            for k in [0,int(loss[:,0,0].argmax()),int(loss[:,1,0].argmax())]:
                examples.append(dict(b=b,k=k,x=[u[k] for u in design],pred=out[k],truth=y[k],loss=loss[k],local=z[k],projected=products[0][k],cmd=cmd[order,sl][:,8*k:8*k+8],obs=obs[order,sl][:,8*k:8*k+8,0],forecast=f[k,order]))
        for j,practice in enumerate([32<=b<56,80<=b<96]):
            if practice:
                for r,x in zip(readers[j],design):r.update(x,y[:,j])
        if b==55:old=[r.w.copy() for r in readers[0]]
    assert all(np.array_equal(r.w,w) for r,w in zip(readers[0],old))
    s=np.array([t['score'] for t in logs]);early=s[24:32,0].mean(0);late=s[-32:].mean(0)
    def gates(i):
        return [late[0,i]<=1.25*early[i]+.05,*(late[:,i]<=.8*late[:,5]),*(late[:,i]<=1.25*late[:,4]+.05),*(late[:,i]<=1.25*late[:,3]+.05)]
    return dict(log=logs,examples=examples,early=early,late=late,gates=gates(0),ref=gates(2),overlap=overlap,bases=bases,beats=bool(late[0,0]<=.85*late[0,1]))
def run(seed):
    rows=[stream(seed,k) for k in (False,True)]
    return dict(seed=seed,rows=rows,shared=bool(all(rows[0]['gates'])),separate=bool(all(rows[1]['gates'])))
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(38800,38820)],default=lambda x:x.tolist(),allow_nan=False))
