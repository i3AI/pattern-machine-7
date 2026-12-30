from source import world,Hierarchy,Ridge,np,json
from pathlib import Path
from pm7.graph_v1 import Router,Graph
here=Path(__file__).resolve().parent

def run(seed):
    cmd,obs,a,state=world(seed)
    net=Hierarchy();router=Router(8);rng=np.random.default_rng([seed,387])
    order=rng.permutation(8)
    readers=[[Ridge(k) for k in [4]*5+[2]] for j in range(2)]
    logs=[];examples=[]
    for b in range(128):
        sl=slice(b*512,(b+1)*512)
        live,z,p,f=net.observe(cmd[:,sl],obs[:,sl])
        v=router.products(z[:,order])
        if b<16:
            router.observe(v);continue
        if b==16:
            scores=router.scores()
            learned=np.argsort(-scores)[:16]
            supplied=np.where((order[router.i]<4)!=(order[router.j]<4))[0]
            edges=[learned,rng.permutation(28)[:16],supplied,np.arange(28)]
            graphs=[Graph(e) for e in edges]
        codes=[g.observe(v) for g in graphs]+[live[:,:2],live[:,:0]]
        if b<32:continue
        t=np.arange(64*b,64*b+63)
        design=[np.column_stack([np.ones(63),a[t],u[:-1]]) for u in codes]
        out=np.stack([np.column_stack([x@r.w for x,r in zip(design,bank)]) for bank in readers],1)
        y=state[t+1];loss=(out-y[:,:,None])**2
        logs.append(dict(b=b,score=loss.mean(0)))
        if b in [56,63,79,94,96,110,127]:
            for k in [0,int(loss[:,0,0].argmax()),int(loss[:,1,0].argmax())]:
                examples.append(dict(b=b,k=k,x=[u[k] for u in design],pred=out[k],truth=y[k],loss=loss[k],local=z[k],upper=p[k],cmd=cmd[:,sl][:,8*k:8*k+8],obs=obs[:,sl][:,8*k:8*k+8,0],forecast=f[k]))
        for j,practice in enumerate([32<=b<56,80<=b<96]):
            if practice:
                for r,x in zip(readers[j],design):r.update(x,y[:,j])
        if b==55:old=[r.w.copy() for r in readers[0]]
    assert all(np.array_equal(r.w,w) for r,w in zip(readers[0],old))
    scores0=np.array([t['score'] for t in logs])
    early=scores0[24:32,0].mean(0);late=scores0[-32:].mean(0)
    gates=[late[0,0]<=1.25*early[0]+.05,*(late[:,0]<=.8*late[:,5]),*(late[:,0]<=1.25*late[:,2]+.05),*(late[:,0]<=1.25*late[:,3]+.05)]
    return dict(seed=seed,log=logs,examples=examples,old=old,early=early,late=late,gates=gates,passes=bool(all(gates)),beats=bool(np.all(late[:,0]<=.85*late[:,1])),edges=edges,order=order,pairs=np.column_stack([router.i,router.j]),scores=scores)
if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(i) for i in range(38700,38720)],default=lambda x:x.tolist(),allow_nan=False))
