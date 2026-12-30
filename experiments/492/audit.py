from run import *
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-8,atol=1e-8)
def validate(k,row):
    v,u,L,M,q,mask,y,labels,noise=world(k)
    phases,p,query,truth,goals,eps,(A,T,z)=old.world(k)
    eq(A,M);eq(q,z);eq(y,truth);eq(labels,goals);eq(noise,eps)
    eq(L[4096].T@L[4096],np.eye(8))
    eq(np.isfinite(v).sum(1),np.full(len(v),6))
    for i,l in enumerate([0,4096,6144]):
        x,a,_,_=phases[i];eq(a,u[l:l+len(a)])
        if i!=1:eq(x,np.nan_to_num(v[l:l+len(a)]))
        else:eq(np.isfinite(v[l:l+len(a),p]),x!=0)
    B=accumulate(v,u)
    for t in [64,2048,4095,4096,4352,6144,7168]:
        for j in I:
            ids=np.flatnonzero(np.isfinite(v[1:t+1,j]))
            f=(v[ids+1,j]*.98**np.arange(len(ids)-1,-1,-1))@u[ids]
            eq(f/np.linalg.norm(f),B[t,j])
    if k==0:
        vv=v.copy();vv[4353:]*=-1
        eq(accumulate(vv,u)[:4353],B[:4353])
    idx=np.arange(len(q));goal=y[idx,labels];err=((y+eps[:,None]-goal[:,None])**2).sum(-1)
    eq(row['random'],err.mean());eq(row['oracle'],(eps*eps).sum(1).mean())
    for r,t in zip(row['rows'],times):
        eq(r['frame'],B[t]);eq(r['agreement'],np.trace(B[t].T@L[t]@M)/8)
        selected=np.array(r['selected']);loss=err[idx,selected].mean(1)
        eq(r['loss'],loss);eq(r['score'],100*(err.mean()-loss)/(err.mean()-row['oracle']))
        eq(r['accuracy'],(selected==labels).mean(1))
        if t==4352:eq(selected[4],selected[5])
        if t in (4096,6144):eq(selected[5],selected[6])
        for e in r['samples']:
            j=e['i'];eq(e['actual'],(y[j,selected[:,j]]+eps[j])@L[t].T)
            eq(e['x'],np.where(mask[j],L[t]@q[j],0));eq(e['goal'],goal[j]@L[t].T)
        for a in (range(8) if k<2 else [0,4] if t==4352 else []):
            if a==6:continue
            start={3:0,4:t-256,5:0 if t<4096 else 4096 if t<6144 else 6144}.get(a,0)
            x=np.nan_to_num(v[start:t]);target=v[start+1:t+1];control=u[start:t]
            test=np.where(mask,q@L[t].T,0);R=np.eye(8)
            if a in [0,1,2,7]:
                H=(L@M if a==2 else B[np.minimum(np.arange(len(B)),2048)] if a==1 else B)
                R=H[t];test=test@R
                x=(x[:,None]@H[:t])[:,0]
                target=(np.nan_to_num(target)[:,None]@(H[1:t+1] if a==2 else H[:t]))[:,0]*4/3
            def design(x,b):
                Z=np.column_stack([np.ones(len(x)),x,b,*[x*j[:,None] for j in b.T]])
                return Z[:,:17] if a==7 else Z
            X=design(x,control)
            weights=[]
            for obs in target.T:
                good=np.isfinite(obs);Q=X[good]
                weights.append(np.linalg.solve(Q.T@Q+np.eye(X.shape[1]),Q.T@obs[good]))
            pred=(design(np.repeat(test,112,0),np.tile(U,(256,1)))@np.array(weights).T@R.T).reshape(256,112,8)
            eq(selected[a],((pred-(goal@L[t].T)[:,None])**2).sum(-1).argmin(1))
            eq(r['forecast'][a],((pred-y@L[t].T)**2).mean())
            for e in r['samples']:eq(e['forecast'][a],pred[e['i'],e['chosen'][a]])
if __name__=='__main__':
    rows=json.loads((here/'results.json').read_text());ref=json.loads((here/'estimates.json').read_text())
    for k,r in enumerate(rows):validate(k,r)
    s=np.array([[q['score'] for q in r['rows']] for r in rows])
    idx=np.random.default_rng([492,2]).integers(0,24,(50000,24))
    w=np.array([np.bincount(v,minlength=24) for v in idx])/24
    for key,x in [('delta',s[:,:,:1]-s),('retained',s[:,-1]-s[:,0]),('opportunity',s[:,:,2]-s[:,:,4])]:
        a=x.reshape(24,-1);lo,hi=np.percentile(w@a,[2.5,97.5],axis=0)
        eq(np.array(ref[key]).reshape(-1,5),np.c_[a.mean(0),lo,hi,(a>0).sum(0),a.min(0)])
    print('checked worlds, sensor rotations, response timing, commands, scores and intervals')
