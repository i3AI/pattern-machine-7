from run import *
rows=json.loads((here/'results.json').read_text())
s=json.loads((here/'estimates.json').read_text())
def check(a,b):np.testing.assert_allclose(a,b,atol=1e-9,rtol=1e-9)
for key,v in estimate(rows).items():
    for a,b in zip(v,s[key]):check(a,b)
for row in rows:
    y,m,o,state=world(row['seed'],row['d'])
    alt=y.copy();alt[~m]=999
    saved=np.array(row['values'])
    for u in (0,1):
        j=1-u;valid=m[:,u]&np.r_[False,m[:-1,u]]
        x,f=local(alt[:,u],m[:,u])
        z,basis=features(x,f,state,valid)
        # Check calibration with only a prefix.
        zp,bp=features(x[:256],f[:256],state[:256],valid[:256])
        check(zp,z[:256])
        for a,b,c in zip(basis,bp,row['bases'][u]):check(a,b);check(a,c)
        for i,h in enumerate((1,3)):
            p=read(z,valid,alt[:,j],m[:,j],h)
            v=saved[(saved[:,1]==j)&(saved[:,2]==i)]
            ids=v[:,0].astype(int)
            check(v[:,3:10],np.mean((p[ids]-y[ids+h,j,None])**2,2))
            g=v[:,3:].reshape(10,13,10)
            check([a.mean((0,1)) for a in (g,g[:2],g[2:6],g[6:],g[6:7],g[7:])],row['cost'][12*j+6*i:12*j+6*i+6])
            for e in row['samples'][8*j+4*i:8*j+4*i+4]:
                t=e['t']
                check(e['x'],x[t]);check(e['f'],f[t]);check(e['z'],z[t])
                check(e['other'],y[t+1:t+6:2,u]);check(e['target'],y[t+h,j]);check(e['out'][:7],p[t])
                check(v[ids==t,3:][0],np.mean((np.array(e['out'])-y[t+h,j])**2,1))
                starts=np.arange(t-h+1)
                a=starts[valid[starts]&m[starts+h,j]]
                X=z[a,0];Y=y[a+h,j]
                w=.9**(np.arange(len(a)-1,-1,-1)[:,None]/2)
                coef=np.linalg.lstsq(np.vstack([w*X,np.sqrt(.1+.9**len(a))*np.eye(8)]),np.vstack([w*Y,np.zeros((8,16))]),rcond=None)[0]
                check(z[t,0]@coef,p[t,0])
print('Hidden perturbation, calibration prefixes, 384 trajectory refits, all samples and estimates checked')

