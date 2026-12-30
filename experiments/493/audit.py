from run import *
import copy
def eq(a,b):np.testing.assert_allclose(a,b,atol=2e-8,rtol=2e-8)
def main():
    rows=json.loads((here/'results.json').read_text())
    ref=json.loads((here/'estimates.json').read_text())
    old=json.loads((here.parent/'492/results.json').read_text())
    data=[prev.world(k) for k in range(24)]
    v=np.stack([d[0] for d in data]);u=np.stack([d[1] for d in data])
    teach=[];errs=[];system=System(24)
    samples=[];targets=[]
    for i in range(7168):
        if i in [509,4095,4161,6143]:
            other=copy.deepcopy(system)
            a,b,c=other.tick(v[:,i],u[:,i],-v[:,i+1])
        R=system.sensors.B[24]
        z=np.nan_to_num(v[0,i])@R
        samples.append(np.r_[1,z,u[0,i],np.outer(u[0,i],z).ravel()])
        targets.append(np.nan_to_num(v[0,i+1])@R*(8/6))
        p,x,h=system.tick(v[:,i],u[:,i],v[:,i+1])
        if i in [509,4095,4161,6143]:eq([a,b,c],[p,x,h])
        eq(x[:24],u[:,i])
        if i<2048:eq(x[24:48],x[48:72])
        assert np.array_equal(system.sensors.p,system.sensors.p.swapaxes(-1,-2))
        teach.append(x[::24].copy())
        errs.append((np.nan_to_num(p.reshape(5,24,8).transpose(1,0,2)-v[:,i+1,None])**2).sum(2)/6)
        if i+1 not in prev.times:continue
        j=prev.times.index(i+1)
        obs=v[0,1:i+2]
        q=np.array(teach)
        for r in range(5):
            for l in I:
                active=np.isfinite(obs[:,l]);D=q[active,r];w=.98**np.arange(len(D)-1,-1,-1)
                G=D.T@(w[:,None]*D)+np.eye(8)*.98**len(D)
                eq(np.linalg.solve(G,D.T@(w*obs[active,l])),system.sensors.w[24*r,l])
                eq(np.linalg.inv(G),system.sensors.p[24*r,l])
        A=np.array(samples);Y=np.array(targets)
        model=system.fit()
        eq(model[24].T,np.linalg.solve(A.T@A+np.eye(81),A.T@Y))
        for k,row in enumerate(rows):
            t=row['rows'][j];e=row['online'][j];V,act,L,M,state,mask,truth,labels,noise=data[k]
            eq(x[k::24],e['teach']);eq(p[k::24],e['pred']);eq(t['frame'],system.sensors.B[k::24])
            goal=truth[np.arange(256),labels]
            cost=((truth+noise[:,None]-goal[:,None])**2).sum(-1)
            c=np.array(t['selected'])
            loss=cost[np.arange(256),c].mean(1)
            eq(t['score'],100*(cost.mean()-loss)/(cost.mean()-cost[np.arange(256),labels].mean()))
            if k==0:
                test=np.where(mask,state@L[i+1].T,0)
                for m in range(5):
                    B=system.sensors.B[24*m];Z=test@B
                    base=model[24*m];g=goal@L[i+1].T
                    pred=np.stack([(np.c_[np.ones(256),Z,np.tile(a,(256,1)),np.hstack([Z*num for num in a])]@base.T)@B.T for a in U],1)
                    eq(c[m],((pred-g[:,None])**2).sum(2).argmin(1))
                    for t0 in t['samples']:
                        a=t0['i'];eq(t0['forecast'][m],pred[a,c[m,a]])
    E=np.stack(errs,1).reshape(24,112,64,5).mean(2)
    eq(E,[r['error'] for r in rows])
    e=E[:,64:96].mean(1)
    z=np.concatenate([np.array([[q['score'] for q in r['rows']] for r in rows]),np.array([[q['score'] for q in r['rows']] for r in old])[:,:,[0,2,4]]],2)
    f=z[:,3:5].mean(1);eq(ref['change'],f.mean(0));eq(ref['mean'],z.mean(0));eq(ref['mse'],e.mean(0))
    idx=np.random.default_rng([493,2]).integers(0,24,(50000,24))
    w=np.array([np.bincount(v,minlength=24) for v in idx])/24
    for key,d in [('delta',f[:,1:2]-f),('sensing',100*(1-e[:,1:2]/e)),('retained',z[:,-1]-z[:,0])]:
        lo,hi=np.percentile(w@d,[2.5,97.5],axis=0)
        eq(ref[key],np.c_[d.mean(0),lo,hi,(d>0).sum(0),d.min(0)])
    print('symmetric matrices, weighted fits, causal exclusion, measurements, actions and intervals verified')
if __name__=='__main__':main()
