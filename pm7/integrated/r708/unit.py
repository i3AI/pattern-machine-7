import numpy as np
class Fit:
    def __init__(self,w,d):
        self.a=np.zeros((w,w));self.b=np.zeros((w,d));self.w=self.b.copy()
    def update(self,x,y):
        self.a=.95*self.a+x.T@x
        self.b=.95*self.b+x.T@y
        self.w=np.linalg.solve(self.a+np.eye(len(self.a)),self.b)
def features(*parts):
    return np.column_stack((np.ones(len(parts[0])),*parts))
class Level:
    def __init__(self,mode,depth=2):
        self.mode=mode
        self.child=Level(mode,depth-1) if depth else None
        self.local=Fit(9,8);self.join=Fit(17,8)
        self.prev=np.zeros(8);self.last=np.r_[1.,np.zeros(16)]
        self.hold=np.zeros((3,8));self.err=np.zeros(8);self.total=np.zeros(8)
        self.age=0;self.threshold=2.;self.count=0
    def events(self,x,errors):
        idx=[];messages=[]
        for t,e in enumerate(errors):
            self.err+=e;self.total+=x[t];self.age+=1
            v=e if self.mode=='peak' else self.err
            fire=self.age==4 if self.mode=='periodic' else (self.age>=16 or v@v>self.threshold)
            if self.mode!='periodic':self.threshold*=1.030454533953517 if fire else .9900498337491681
            if fire:
                messages.append(self.total/self.age)
                self.err.fill(0);self.total.fill(0);self.age=0;self.count+=1;idx.append(t)
        self.indices=np.array(idx,int)
        return self.indices,np.asarray(messages).reshape(-1,8)
    def step(self,x):
        past=np.vstack((self.prev,x))[:-1]
        prev=features(past)
        own=features(x)@self.local.w
        if self.child is not None:
            idx,msg=self.events(x,x-prev@self.local.w)
            up=self.child.step(msg)
            returned=np.concatenate((self.hold[None],up),axis=0)
            held=returned[np.searchsorted(idx,np.arange(len(x)),side='right')]
            self.hold=returned[-1].copy()
            joint=features(x,held[:,0])
            pred=joint@self.join.w
            self.join.update(np.vstack((self.last,joint))[:-1],x)
            if len(x):self.last=joint[-1].copy()
        else:pred=own
        self.local.update(prev,x)
        if len(x):self.prev=x[-1].copy()
        return np.stack([pred,own,x],1)
class Net:
    def __init__(self):
        self.levels=[Level(s) for s in ('sum','periodic','peak')]
        self.fits=[Fit(w,16) for w in [17,17,17,17,9,17,17,33]]
        self.history=np.zeros((16,8));self.delay=np.zeros((64,8))
    def encode(self,x):
        outputs=[];traces=[];counts=[]
        for level in self.levels:
            old=level.hold.copy()
            idx,msg=level.events(x,x-features(np.vstack((level.prev,x))[:-1])@level.local.w)
            returned=np.concatenate([old[None],level.child.step(msg)])
            y=returned[np.searchsorted(idx,np.arange(len(x)),side='right')]
            level.hold=returned[-1].copy()
            level.local.update(features(np.vstack((level.prev,x))[:-1]),x)
            level.prev=x[-1].copy()
            outputs.append(y[:,0]);traces.append([idx,idx[level.child.indices]])
            counts.append([level.count,level.child.count])
            if len(outputs)==1:first=y
        history=np.vstack([self.history,x])
        delayed=np.vstack([self.delay,first[:,0]])
        self.history=history[-16:].copy();self.delay=delayed[-64:].copy()
        xx=[features(x,u) for u in outputs]+[features(x,first[:,1]),features(x),features(x,first[:,2]),features(x,delayed[:-64]),features(x,history[15:-1],history[12:-4],history[:-16])]
        return xx,counts,traces
    def step(self,x):
        xx,counts,traces=self.encode(x)
        y=np.column_stack([x[1:241],sum(x[j:j+240] for j in range(9,17))/8])
        p=np.stack([u[:240]@f.w for u,f in zip(xx,self.fits)],1)
        for u,f in zip(xx,self.fits):f.update(u[:240],y)
        return p.reshape(240,8,2,8),y.reshape(240,2,8),xx,counts,traces
