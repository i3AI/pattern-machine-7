from run import *
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-8)
def probe():
    z,p,m,_=data(0,True);z=z[:146].copy()
    old=np.stack([a[4] for a in observe(z,m,p)])
    for t in (4,128,144):
        for i in (0,5):
            y=z[:t+2].copy();y[-1,i]+=10
            new=list(observe(y,m,p))[-1][4]
            eq(old[t,:,np.arange(8)!=i,:],new.transpose(1,0,2)[np.arange(8)!=i])
def audit():
    probe()
    gain,prior,rank,base,scores=[np.load(here/(f+'.npy')) for f in ['gain','prior','rank','base','scores']]
    eq(base,np.load(here.parent/'622'/'scores.npy').reshape(12,-1,4,4)[:,5376:,0,0])
    eq(gain.diagonal(axis1=2,axis2=3),0)
    rows=json.loads((here/'results.json').read_text());assert len(rows)==12
    for k,row in enumerate(rows):
        z,p,m,g=data(k,True);n=len(m)//8
        rng=np.random.default_rng([624,k]);goals=np.stack([rng.permutation(8) for _ in range(n)])
        raw=z[1:].reshape(n,8,8,8).mean(1)
        a,b,o=map(np.stack,zip(*predict(gain[k],raw,rank[k])))
        eq(a[:,0],(b[:,:,:,None]*o).sum(2));eq(a[:,1],gain[k,:-1]);eq(a[:,2],gain[k,:-1].cumsum(0)/np.arange(1,n)[:,None,None]);eq(a[:,5],rank[k,1:])
        for t in (2,30,610,n-1):
            for h,x in enumerate([gain[k],raw]):
                for j in range(8):
                    X=np.column_stack([x[:t-1,j],np.ones(t-1)])
                    eq(a[t-1,3+h,j],np.r_[x[t-1,j],1]@np.linalg.solve(np.eye(9)+X.T@X,X.T@gain[k,1:t,j]))
        if k==0:
            y=gain[k,:41].copy();y[40]+=100
            eq(list(predict(y,raw,rank[k]))[-1][0],a[39])
        alls=np.zeros((n,9));choices=np.zeros((n,6),int)
        for t in range(1,n):
            target=goals[t,:3];s=np.sort(goals[t,3:])
            pred=a[t-1][:,target].sum(1)
            pick=s[pred[:,s].argmax(1)]
            choices[t]=pick
            cost=(prior[k,t,target,None]-gain[k,t,target]).mean(0)
            alls[t]=[*cost[pick],cost[s].mean(),prior[k,t,target].mean(),cost[s].min()]
        eq(alls,scores[k])
        groups=[np.unique(ids//8,return_counts=True) for ids in g[:5]+g[6:]]
        groups=[u[(cnt==8)&(u>=2)] for u,cnt in groups]
        eq([len(h) for h in groups],row['count'])
        cost=np.array([alls[h].mean(0) for h in groups])
        eq(cost,row['cost']);eq(cost[:,0]<cost[:,6],row['win'])
        for ids,first,worst in zip(groups,row['samples'][::2],row['samples'][1::2]):
            assert first['i']==ids[0] and worst['i']==ids[(alls[ids,0]-alls[ids,6]).argmax()]
            for r in (first,worst):
                t=r['i'];j=goals[t,:3];s=np.sort(goals[t,3:])
                for key,val in dict(targets=j,allowed=s,prev=gain[k,t-1,j],raw=raw[t-1,j],target=gain[k,t,j],pred=a[t-1][:,j],pick=choices[t],cost=(prior[k,t,j,None]-gain[k,t,j]).mean(0)[s],loss=alls[t],weights=b[t-1,j[0]],opts=o[t-1,j[0]],x=z[8*t],y=z[8*t+1]).items():eq(r[key],val)
                assert np.array(r['fore']).shape==(5,8)
    print('624 verified lower baseline, timing probes, costs, decisions, splits and samples')
if __name__=='__main__':audit()
