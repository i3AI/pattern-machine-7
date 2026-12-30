from run import *
import itertools
def eq(a,b):np.testing.assert_allclose(a,b,atol=2e-8,rtol=2e-8)
def branch(z,A,b,eps=0):
    children=[z@mat.T+offset for mat,offset in zip(A,b)]
    return np.stack(children,2).reshape(len(z),-1,8)+eps
def audit(t,k,d,models,r):
    L=d[2][t];B,W=models[0];U=np.array(r['commands'])
    M,T,s=prev.prev.prev.old.world(k)[-1]
    physA=.68*np.eye(8)+.12*np.eye(8)[np.arange(8)-1]+.55*np.tensordot(U,T,axes=1)
    physb=U@M.T
    A=W[:,1:9]+sum(U[:,j,None,None]*W[:,17+8*j:25+8*j] for j in range(8))
    b=U@W[:,9:17].T+W[:,0]
    g=np.array(r['groups']);rep=np.array(r['rep'])
    if t==4095:
        rng=np.random.default_rng([495,k]);eq(g[2].ravel(),rng.permutation(16))
        eq(g[1]%4,np.tile(np.arange(4)[:,None],(1,4)))
        for h,ids in zip([4,6],r['flat']):eq(ids,rng.choice(4**h,2*4**(h//2),replace=False))
        # Recover the affine distance from responses to zero and unit vectors.
        y=branch(branch(np.vstack([np.zeros(8),np.eye(8)])[:,None],A,b),A,b)
        features=np.concatenate([y[0],.5*(y[1:]-y[:1]).transpose(1,0,2).reshape(16,-1)],1)
        D=((features[:,None]-features[None])**2).sum(2)
        sets=[list(range(16))]
        for _ in range(2):
            nxt=[]
            for a in sets:
                i,j=max(itertools.combinations(a,2),key=lambda z:D[z])
                z=sorted(a,key=lambda x:D[i,x]-D[j,x])
                nxt.extend([z[:len(a)//2],z[len(a)//2:]])
            sets=nxt
        eq(sets,g[0])
        for groups,picks in zip(g,rep):
            eq(np.sort(groups.ravel()),np.arange(16))
            for m,c in zip(groups,picks):
                eq(c,m[D[m[:,None],m].sum(1).argmin()])
    for h,(H,cmd,ids,target,truth,actual,noise) in enumerate(tasks(k,d)):
        eq(cmd,U)
        rec=r['blocks'][prev.times.index(t)][h];q=np.array(rec['choice']);idx=np.arange(len(ids))
        x=np.where(d[5][ids],s[ids]@L.T,0)
        sim=s[ids,None];z=(x@B)[:,None];real=sim.copy()
        for j in range(H):
            sim=branch(sim,physA,physb)
            real=branch(real,physA,physb,noise[:,j,None])
            z=branch(z,A,b)
        eq(sim,truth);eq(real,actual)
        goal=sim[idx,target];pred=z@B.T
        costs=np.sum((pred-(goal@L.T)[:,None])**2,axis=2)
        eq(q[4],costs.argmin(1))
        f=np.array(r['flat'][h]);eq(q[3],f[costs[:,f].argmin(1)])
        assert len(set(f))==2*4**(H//2)
        code=lambda a:sum(v*16**j for j,v in enumerate(reversed(a)))
        for l,(groups,picks) in enumerate(zip(g,rep)):
            first=np.array([code(v) for v in itertools.product(picks,repeat=H//2)])
            selected=costs[:,first].argmin(1)
            for i,a in enumerate(selected):
                groupidx=[int(j) for j in np.base_repr(a,base=4).zfill(H//2)]
                sub=np.array([code(z) for z in itertools.product(*groups[groupidx])])
                assert len(sub)+len(first)==len(f) and len(set(sub)|set(first))==len(f)-1
                assert q[l,i]==sub[costs[i,sub].argmin()]
        err=np.sum((real-goal[:,None])**2,2)
        cost=np.r_[err[idx,q].mean(1),err.mean()]
        eq(cost,rec['cost']);eq(rec['score'],100*(cost[-1]-cost)/(cost[-1]-err[idx,target].mean()))
        eq(rec['exact'],(q==target).mean(1))
        for e in rec['samples']:
            i=e['i'];eq(x[i],e['x']);eq(pred[i,q[:,i]],e['pred']);eq(real[i,q[:,i]]@L.T,e['actual'])
            eq(e['goal'],goal[i]@L.T)
if __name__=='__main__':
    rows=json.loads((here/'results.json').read_text())
    for t,k,d,models in prev.snapshots():
        audit(t,k,d,models,rows[k])
        if k==23:print(t,flush=True)
    s=np.array([[[q['score'] for q in b] for b in r['blocks']] for r in rows])
    z=(s[:,2]+s[:,3])/2;ref=json.loads((here/'estimates.json').read_text())
    eq(ref['late'],z.mean(0));eq(ref['mean'],s.mean(0))
    idx=np.random.default_rng([495,2]).integers(0,24,(50000,24))
    w=np.array([np.bincount(v,minlength=24) for v in idx])/24
    for j in (0,1):
        v=z[:,j,:1]-z[:,j];lo,hi=np.percentile(w@v,[2.5,97.5],axis=0)
        eq(ref['delta'][j],np.c_[v.mean(0),lo,hi,(v>0).sum(0),v.min(0)])
    print('checked frozen groups, limited budgets, all selected routes against unrestricted primitive scoring, physical costs and intervals')
