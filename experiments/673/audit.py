import json,importlib,sys,numpy as np
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.673.run')
def eq(x,y):np.testing.assert_allclose(x,y,atol=1e-8,rtol=1e-7)
from concurrent.futures import ProcessPoolExecutor
def check(r):
    k=r['k'];H=np.load(m.here/'scores.npy')[k];cost=[]
    for d,w in enumerate((24,64)):
        X,C,B,order,A,O,D,F=m.world(k,w);v=r['data'][d]
        eq(order,v['order'])
        pick=np.argmax(np.linalg.norm((B[:256].reshape(-1,12)-1.25).T@(O[:256]*A[:256,:,None]).reshape(-1,6),axis=1))
        assert pick==v['pick']
        masks=np.random.default_rng([673,k,w,4]).random((576,2))<.5
        mask=np.empty((576,4),bool);mask[:,::2]=masks;mask[:,1::2]=~masks
        G=np.random.default_rng([673,k,w,3]).normal(size=(64,6));G/=np.sqrt((G**2).sum(1))[:,None]
        net=m.System(k+500,w)
        from pm7.integrated.r669.system import new
        cur,prev=new(7,6),new(7,6)
        calibration=[];fast=[];worst=0
        for t,(x,c) in enumerate(zip(X,C)):
            y=c[np.arange(256)[:,None]+[2,8]*2,[0,0,1,1]]
            a,now,p,L=net.predict(x,t)
            if t>=384:
                z=a[0].reshape(4,64,6)
                cf=np.stack([np.r_[(z[j,:32 if flag else 2]**2).mean(0),1] for j,flag in enumerate(mask[t])])
                pf=np.vstack([last,a[2][:3]])
                cp=cf@cur.w;pp=pf@prev.w
                if t<512:
                    label=O[t]*A[t,:,None]
                    if t>=448:calibration.append(np.stack([cp,pp,label,D[t]],1))
                    cur.update(cf,np.sign(label-cp));prev.update(pf,np.sign(label-pp))
                else:
                    if t==512:
                        cc=np.vstack(calibration);W=[]
                        for i in (0,1):
                            cx,px,obs,true=cc[mask[448:512].ravel()==i].transpose(1,0,2)
                            e=np.mean((cx-obs)**2);g=np.mean((px-obs)**2)
                            eq([e,g],v['err'][i])
                            h=np.linalg.lstsq((cx-px).reshape(-1,1),(true-px).ravel(),rcond=None)[0][0]
                            W.append([g/(e+g),np.clip(h,0,1)])
                        eq(np.transpose(W),v['weights'])
                    rate,priv=np.array(W)[mask[t].astype(int)].T[:,:,None]
                    P=np.stack([pp+rate*(cp-pp),cp,pp,(cp+pp)/2,old+rate*(cp-old),pp+priv*(cp-pp),np.zeros_like(cp)],1)
                    ix=4*(t-512);eq(P,v['trace'][ix:ix+4])
                    act=np.where(P@G.T<0,-1,1);value=D[t]@G.T
                    loss=2*abs(value[:,None])*(np.sign(value[:,None])!=act)
                    worst=max(worst,loss[:,0].max())
                    eq(H[d,ix:ix+4,0],loss.mean(2));eq(H[d,ix:ix+4,1],np.mean((P-D[t,:,None])**2,2))
                    fast.append(((p[:,:2]-y[:,None])**2).reshape(256,2,2,2).mean((0,3)))
                    for item in v['cases']:
                        if t!=item['t']:continue
                        i=item['i'];g=item['g'];b=i*64+31
                        for key,l in dict(x=x[b],current=c[b],target=y[b],goal=G[g],bank=B[t,i],ar=cf[i],at=pf[i],P=P[i],D=D[t,i],act=act[i,:,g],loss=loss[i,:,g],full=mask[t,i],future=x[[b+2,b+8]]).items():eq(item[key],l)
                        for key,l in dict(z=a[0][b],a=a[2][i],slow=a[3][i,0],fast=p[b],now=now[b],truth=x[[b+2,b+8]]@net.net.sender.w).items():eq(item['io'][key],l)
                        eq(item['io']['latent'][0],L[0][b]);eq(item['io']['latent'][1],L[3][b])
                old=pp.copy()
            last=a[2][-1].copy()
            if t<512:net.update(t,x,a,y,B[t,:,pick,None],None)
        eq(worst,v['cases'][1]['loss'][0]);eq(np.mean(fast,0),v['fast'])
        full=mask[512:].ravel();f=F[:,:,0].ravel();change=f[-256:]!=f[-257:-1]
        for i,s in enumerate([np.ones(256,bool),~full,full,change,~change,change&full,change&~full]):
            assert s.sum()==v['count'][i];cost.extend(H[d,s].mean(0))
    eq(r['cost'],cost);eq(r['win'],np.array(cost)[:,0]<np.array(cost)[:,1])
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([673,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

