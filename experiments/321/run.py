from pathlib import Path
import numpy as np,sys,json,runpy
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.hierarchy_v1 import Hierarchy,neighbors,history,Fit
base=runpy.run_path(str(here.parent/'296/run.py'))

def process(seq,check=False,example=False):
    z=np.vstack((seq[0],seq))
    x=neighbors(z[:-1]);y=z[1:];h=history(x);v=history(y[:,:,None])
    net=Hierarchy();near=[];far=[];trace=[];slots=[];merges=0
    for t in range(0,len(seq),4):
        sl=slice(t,t+4)
        f=net.forecast(z[t])
        g,m,w=net.observe(x[sl],y[sl],h[sl],v[sl])
        merges+=int(m)
        if check and t in (4,400,1024):
            assert np.array_equal(h[t],x[t-4:t].transpose(1,0,2))
            assert np.array_equal(v[t,:,:,0],y[t-4:t].T)
        if t%1024==1020:
            slots.append([net.lower.bank.size,merges]);merges=0
        if example and t%1024 in (4,512):
            trace.append(dict(tick=t+1,x=z[t],prev=z[t-1],four=f,path=net.path,short=g,w=w,target=y[sl]))
        far.append(f);near.append(g.transpose(1,0,2))
    return np.concatenate(near),np.stack(far),trace,slots

def pooled(z):
    fit=Fit(4,1)
    x=np.concatenate((neighbors(z[:-1]),np.vstack((z[0],z[:-2]))[:,:,None]),axis=2)
    predictions=[]
    for t,h in enumerate(x):
        if t==101:
            X=x[:t].reshape(-1,4);Y=z[1:t+1].reshape(-1,1)
            assert np.allclose(fit.predict(h),h@np.linalg.solve(.05*np.eye(4)+X.T@X,X.T@Y))
        predictions.append(fit.predict(h)[:,0])
        fit.update(h,z[t+1,:,None])
    return np.array(predictions)

def run(seed):
    draws=[base['generate'](seed+100000*i)[0][:,off:off+1024] for i,off in enumerate([13,27,41,55])]
    row=dict(seed=seed)
    for j,name in enumerate(base['worlds']):
        a,b,c,d=[v[(j+i)%3] for i,v in enumerate(draws)]
        assert not np.array_equal(a,d)
        seq=np.concatenate((a,b,c,d));z=np.vstack((seq[0],seq))
        near,far,examples,counts=process(seq,True,True)
        ad=process(np.concatenate((a,d)));bb=process(b);cc=process(c)
        assert np.array_equal(near[:1024],ad[0][:1024]) and np.array_equal(far[:256],ad[1][:256])
        if seed==32100 and j==0:
            other=seq[:516].copy();other[513:]*=-1
            u=process(other)
            assert np.allclose(u[0][:513],near[:513]) and np.allclose(u[1],far[:129])
        def separate(i):
            prev,nxt=np.split(ad[i],2)
            return np.concatenate((prev,bb[i],cc[i],nxt))
        pn=pooled(z)
        N=np.concatenate((near,np.stack((z[:-1],separate(0)[:,1],pn),1)),1)
        F=np.concatenate((far,np.stack((z[:-1:4],separate(1)[:,0]),1)),1)
        for e in examples:
            t=e['tick']-1
            e.update(near=N[t],far=F[t//4])
        nl=((N-seq[:,None])**2).mean(-1)
        fl=((F-seq[3::4,None])**2).mean(-1)
        visits=[]
        for i in range(4):
            start=i*1024
            visits.append({label:dict(near=nl[start+u:start+v].mean(0),far=fl[(start+u)//4:(start+v)//4].mean(0)) for label,u,v in [('early',4,256),('late',512,1024)]})
        tests=[visits[i]['early' if i==3 else 'late'] for i in [1,2,3]]
        n=[v['near'] for v in tests];f=[v['far'] for v in tests]
        first=visits[0]['late']['near']
        row[name]=dict(visits=visits,examples=examples,counts=counts,feedback=first[1]<=1.05*first[0] and all(x[1]<=min(.95*x[0],1.2*x[3]+.002) for x in n),long=all(x[0]<=min(.9*x[4],.9*x[5],1.2*x[6]+.002) for x in f))
    return row

if __name__=='__main__':
    (here/'results.json').write_text(json.dumps([run(s) for s in range(32100,32120)],default=lambda x:x.tolist(),allow_nan=False))
