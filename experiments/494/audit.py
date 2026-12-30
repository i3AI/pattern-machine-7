from run import *
import itertools
def eq(a,b):np.testing.assert_allclose(a,b,atol=1e-8,rtol=1e-8)
def check_world(k,row):
    data=prev.prev.world(k);layouts=data[2];M,T,state=prev.prev.old.world(k)[-1]
    for h,(H,cmd,ids,target,truth,actual,eps) in enumerate(tasks(k,data)):
        routes=np.array(list(itertools.product(range(4),repeat=H)))
        pos=np.repeat(state[ids,None],len(routes),axis=1)
        noiseless=pos.copy()
        for j in range(H):
            a=prev.U[cmd[routes[:,j]]]
            def forward(x):
                return .68*x+.12*np.roll(x,1,2)+(a@M.T)[None]+.55*np.einsum('kij,bkj->bki',np.tensordot(a,T,axes=1),x)
            pos=forward(pos)+eps[:,j,None]
            noiseless=forward(noiseless)
        eq(pos,actual);eq(noiseless,truth)
        goal=truth[np.arange(64),target];err=np.sum((pos-goal[:,None])**2,2)
        for j,t in enumerate(times):
            q=row['blocks'][j][h];choice=np.array(q['choice']);eq(target,choice[-1])
            z=err[np.arange(64),choice];avg=np.r_[z.mean(1),err.mean()]
            eq(q['cost'],avg);eq(q['score'],100*(avg[-1]-avg)/(avg[-1]-avg[-2]))
            eq(q['exact'],(choice==target).mean(1))
            eq(q['first'],(routes[choice,0]==routes[target,0]).mean(1))
            assert q['samples'][-1]['i']==np.argmax(z[0]-z[2])
            for e in q['samples']:
                i=e['i'];eq(e['actual'],pos[i,choice[:,i]]@layouts[t].T)
                eq(e['goal'],goal[i]@layouts[t].T)
                eq(e['x'],np.where(data[5][ids[i]],state[ids[i]]@layouts[t].T,0))
def audit_plans(t,k,d,models,row):
    for h,(H,cmd,ids,target,truth,actual,eps) in enumerate(tasks(k,d)):
        U=prev.U[cmd];mat=d[2][t];x=np.where(d[5][ids],d[4][ids]@mat.T,0)
        goal=truth[np.arange(64),target]@mat.T
        q=row['blocks'][times.index(t)][h]
        for m,(R,W) in enumerate(models):
            a=W.copy()
            if m==3:a[:,17:]=0
            B=x@R;z=B[:,None];code=np.zeros(64,int)
            for l in range(H):
                children=[]
                for u in U:
                    T=a[:,1:9].copy()
                    for i,v in enumerate(u):T+=a[:,17+i*8:25+i*8]*v
                    children.append(z@T.T+(a[:,0]+a[:,9:17]@u))
                z=np.stack(children,2).reshape(64,-1,8)
                if m==1 and l+1<H:z=z@R.T@R
                if m==2:
                    j=((z@R.T-goal[:,None])**2).sum(-1).argmin(1)
                    code=4*code+j;z=z[np.arange(64),j,None]
            p=z@R.T
            i=((p-goal[:,None])**2).sum(-1).argmin(1)
            eq(q['choice'][m],code if m==2 else i)
            for e in q['samples']:
                ix=e['i'];eq(p[ix,i[ix]],e['pred'][m])
if __name__=='__main__':
    rows=json.loads((here/'results.json').read_text())
    for k,r in enumerate(rows):check_world(k,r)
    for t,k,d,models in snapshots():audit_plans(t,k,d,models,rows[k])
    s=np.array([[[q['score'] for q in b] for b in r['blocks']] for r in rows])
    z=(s[:,0]+s[:,2]+s[:,3])/3;ref=json.loads((here/'estimates.json').read_text())
    eq(ref['settled'],z.mean(0));eq(ref['mean'],s.mean(0))
    idx=np.random.default_rng([494,2]).integers(0,24,(50000,24))
    w=np.array([np.bincount(v,minlength=24) for v in idx])/24
    for j in (0,1):
        v=z[:,j,:1]-z[:,j];lo,hi=np.percentile(w@v,[2.5,97.5],axis=0)
        eq(ref['delta'][j],np.c_[v.mean(0),lo,hi,(v>0).sum(0),v.min(0)])
    print('all planned routes, physical consequences, examples and estimates checked')
