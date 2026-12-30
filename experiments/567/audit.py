from run import *
rows=json.loads((here/'results.json').read_text())
stats=json.loads((here/'estimates.json').read_text())
def eq(a,b):np.testing.assert_allclose(a,b,rtol=1e-7,atol=1e-8)
for r in rows:
    k,n,j=r['seed'],r['n'],r['family'];m=n//2
    x,y,_,i,s,u,v,_=world(k,n,j)
    L=n*12
    g=np.random.default_rng([567,k,n]).normal(size=(5*m//12,8))
    q=np.repeat(4*g/np.linalg.norm(g,axis=1)[:,None],12,0)
    cuts=[(0,m//2),(0,3*m),(2*m,3*m),(3*m,5*m)]
    for pol,hist in enumerate(r['histories']):
        buttons=np.array(hist['actions'])
        code=np.r_[(i[:L]+1)*s[:L],buttons]
        a=abs(code)-1;b=np.sign(code);T=len(a)
        U=x[a]+(u[:T]-x[i[:T]]*s[:T,None])*b[:,None]
        V=y[a]+(v[:T]-y[i[:T]]*s[:T,None])*b[:,None]
        effects=y[a]*b[:,None]
        state=np.zeros_like(effects)
        for t in range(T):state[t]=.9*state[t-1]+effects[t]
        loss=np.mean((state[L:]-q)**2,1)
        eq(loss,hist['loss'])
        for l,(left,right) in enumerate(cuts):
            eq(r['cost'][l][pol],loss[left:right].mean())
            eq(r['fraction'][l][pol],len(set(abs(buttons[left:right]))-{0})/(n if l==3 else m))
        early=np.zeros_like(U);A=np.zeros_like(x);cnt=np.zeros((len(x),1))
        for t in range(L):
            z=a[t];early[t]=A[z]/(cnt[z]+1.1)
            cnt[z]+=1;A[z]+=U[t]
        for h in range(5*m):
            t=L+h
            if t%16==0 or h==3*m:
                ix=np.where(a[:t-7]<n)[0]
                X=early[ix]
                W=np.linalg.solve(X.T@X+1.1*np.eye(32),X.T@V[ix])
            pred=A/(cnt+1.1)
            early[t]=pred[a[t]]
            if pol==4:
                ix=np.where(a[:t-7]<n)[0]
                p=np.zeros_like(y);np.add.at(p,a[ix],V[ix])
                p/=np.bincount(a[ix],minlength=len(x))[:,None]+1.1
            elif pol==5:p=y
            elif pol==6:p=np.zeros_like(y)
            else:p=pred@W
            base=.9**8*state[t-8]
            if pol not in (3,6):base+=((.9**np.arange(7,0,-1))*b[t-7:t])@p[a[t-7:t]]
            menu=np.arange(n,n+m) if h<3*m else np.arange(n)
            avail=np.setdiff1d(menu,a[L:t]) if h<3*m else []
            if pol==6:assert buttons[h]==0
            elif pol==2 and h<m:assert buttons[h]==n+h+1
            elif pol in (0,3,4) and len(avail) and h%4==0:assert buttons[h]==avail[0]+1
            else:
                bank=np.r_[menu+1,-menu-1]
                cost=np.linalg.norm(base+np.vstack([p[menu],-p[menu]])-q[h],axis=1)
                assert bank[cost.argmin()]==buttons[h],(k,n,j,pol,h)
            for e in r['samples'][pol]:
                if e['h']==h:
                    for key,val in dict(state=state[t-8],goal=q[h],pending=code[t-7:t],action=buttons[h],base=base,pulse=p[a[t]]*b[t],actual=effects[t],out=base+p[a[t]]*b[t],truth=state[t]).items():eq(e[key],val)
            A[a[t]]+=U[t];cnt[a[t]]+=1
    assert r['win']==[r['cost'][1][l]<r['cost'][1][4] for l in range(3)]
draw=np.random.default_rng([567,2]).choice(12,(50000,12))
for i,o in enumerate(stats):
    g=rows[12*i:12*i+12]
    a=np.array([r['cost'] for r in g])
    eq(a.mean(0),o['cost']);eq(np.mean([r['fraction'] for r in g],0),o['fraction'])
    for h,j in enumerate([0,1,2,5]):
        d=a-a[:,:,j,None]
        lo,hi=np.quantile(d[draw].mean(1),[.025,.975],axis=0)
        eq(np.stack([d.mean(0),lo,hi,(d>0).sum(0),d.min(0),d.argmin(0)],-1),o['effects'][h])
print('Reconstructed all menus, causal decisions, delays, losses, coverage, sample traces and intervals')
