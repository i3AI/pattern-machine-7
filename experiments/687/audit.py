import importlib,sys,json,numpy as np
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
sys.path.insert(0,str(Path(__file__).resolve().parents[2]))
m=importlib.import_module('experiments.687.run')
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-10,atol=1e-10)
def check(row):
    k=row['k'];C,A,D,kind,tr,te=m.world(k)
    for (c,b,*_),allowed in zip(tr+te,([1,2,3],[1,2],[0],[3])):
        assert set(((c[:,None]+b)%4).flat)==set(allowed)
    scores=np.load(m.here/'scores.npy')[k]
    def combine(p,r):return p*r/(p*r+(1-p)*(1-r))
    for a,f in enumerate(row['fit']):
        P,M,N,R,T=map(np.array,[f['P'],f['M'],f['N'],f['R'],f['T']])
        for i in range(2):
            u=np.concatenate([t[2][t[3]==i]==t[4][t[3]==i] for t in tr[:a+1]])
            eq(R[i],(u.sum()+1)/(len(u)+2))
        for j,(c,b,l,h,y) in enumerate(te):
            z=2*a+j
            r=np.where(l>0,R[h],1-R[h]);w=np.where(l>0,R[1-h],1-R[1-h])
            prior=np.vstack([P[:,c],P[0,c],np.full(len(c),.5),C[c]])
            m0,m1=[np.stack([H[0,b],H[1,b],H[2,b],H[3,b],H[0,b],H[0,b],truth[b]]) for H,truth in [(M,A),(N,D)]]
            states=[];s=prior.copy()
            for t in range(8):
                states.append(s.copy())
                u=s*np.where(y[:,t]>0,m0[:,:,t],1-m0[:,:,t]);v=(1-s)*np.where(y[:,t]>0,m1[:,:,t],1-m1[:,:,t])
                s=u/(u+v);s[4]=prior[4]
            S=np.stack(states,2);q=S*m0+(1-S)*m1
            tab=T[c[:,None],b]
            if j==0:eq(tab,.5)
            p=np.stack([*combine(q[:6],r),r,q[0],(q[0]+r)/2,combine(q[0],w),combine(tab,r),combine(q[6],r)])
            loss=(p-(y>0))**2;eq(loss,scores[z])
            mask=(h==1)&((q[0]-.5)*l<0)
            assert mask.sum()==row['data'][z]['count']>0
            eq(row['cost'][7*z:7*z+7],np.stack([loss.mean((1,2)),loss[:,:,0].mean(1),loss[:,:,1:].mean((1,2)),loss[:,mask].mean(1),*[loss[:,kind[b]==h].mean(1) for h in range(3)]]))
            for v in row['data'][z]['cases']:
                i=v['i']
                for name,arr in dict(c=c[i],b=b[i],h=h[i],l=l[i],y=y[i],state=S[:,i],match=m0[:,i],minus=m1[:,i],p=p[:,i],tab=tab[i],wrong=w[i]).items():eq(v[name],arr)
    return k
if __name__=='__main__':
    rows=json.loads((m.here/'results.json').read_text())
    with ProcessPoolExecutor(3) as pool:print(list(pool.map(check,rows)))
    a=np.array([r['cost'] for r in rows])
    indices=np.random.default_rng([687,2]).choice(12,(50000,12))
    for i,d in enumerate(json.loads((m.here/'estimates.json').read_text())):
        for j,row in enumerate(d):
            x=a[:,i,j]-a[:,i,0]
            eq(row,[x.mean(),*np.quantile(x[indices].mean(1),[.025,.975]),sum(x>0),min(x),x.argmin()])

