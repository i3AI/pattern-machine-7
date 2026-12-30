from run import *
rows=json.loads((here/'results.json').read_text())
s=json.loads((here/'estimates.json').read_text())
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-10,rtol=1e-9)
for key,v in estimate(rows).items():check(s[key],v)
def tiles(y):
    return np.stack([y[...,i:i+14,j:j+14] for i in (0,14) for j in (0,14)],-3)
for r in rows:
    k=r['seed'];Y,m=world(k)
    for l,v in enumerate(np.array(r['values'])):
        check([v.mean((0,1)),*v.mean(0),v[:32].mean((0,1)),v[32:].mean((0,1))],r['cost'][5*l:5*l+5])
        h=(1,3)[l%2]
        for e in r['samples'][l*3:l*3+3]:
            t=e['t'];check(e['x'],Y[t-1:t+1]);check(e['target'],Y[t+h])
            x=tiles(np.array(e['out']));g=np.array(e['g'])
            check(x,x[5]+g[:,:,None,None]*(x[4]-x[5]))
            a=m[(t-1152)//24]
            loss=((x-tiles(Y[t+h]))**2).mean((-2,-1))
            j=(t-1152)//24*4+t%24//4-1
            check(v[j],[loss[:,a].mean(1),loss[:,~a].mean(1)])
            check(g,r['gains'][l][j])
    if k not in (0,11):continue
    for l,outs in enumerate(streams(Y)):
        for i,h in enumerate((1,3)):
            f=tiles(np.array([outs[j][i] for j in range(len(Y))]))
            y=tiles(Y)
            for e in r['samples'][(2*l+i)*3:(2*l+i)*3+3]:
                t=e['t']
                def feat(o):
                    a=max(0,o-h+1);b=max(0,a-4)
                    E,C=[((v[b:a]-y[b+h:a+h])**2).mean((0,2,3)) if a else np.zeros(4) for v in (f,y)]
                    D=(np.diff(y[max(0,o-4):o+1],axis=0)**2).mean((0,2,3)) if o else np.zeros(4)
                    z=np.stack([(C-E)/(C+E+1e-8),C*0,(D-.001)/(D+.001)])
                    return np.stack([np.ones_like(z),z],2),[E,C,D]
                X,z=feat(t);check(z,e['z'])
                end=t if l else 1151
                starts=np.arange(0,end-h-2,4)
                R=np.array([feat(o)[0] for o in starts])
                B=4*len(R)
                u=(f[:B]-y[:B]);v=y[h:B+h]-y[:B]
                def agg(z):return z.reshape(-1,4,4,14,14).sum((1,3,4))*.9**np.arange(len(R)-1,-1,-1)[:,None]
                G=np.einsum('nmgi,nmgj,ng->mij',R,R,agg(u*u))+np.eye(2)*(.1+.9**len(R))
                H=np.einsum('nmgi,ng->mi',R,agg(u*v))+np.array([.55,0])*.9**len(R)
                w=np.linalg.solve(G,H[...,None]);check(w,e['w'])
                check((X@w)[...,0].clip(0,1),np.array(e['g'])[[0,6,7]])
            if l and k==0:
                t=1156
                alt=Y[:t+8].copy();alt[t+1:]=1-alt[t+1:]
                check(list(predict(alt,record(alt),h))[t][1],r['samples'][(2*l+i)*3]['out'])
print('Verified splits, sample forecasts, 72 independent fits and live causal prefixes')

