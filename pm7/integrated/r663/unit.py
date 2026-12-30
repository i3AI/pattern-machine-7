import numpy as np

def orth(r,i,o):
    return np.linalg.qr(r.normal(size=(i,o)))[0]
def parameters(k,w):
    r=np.random.default_rng([663,k,w,1])
    return [orth(r,i,o) for i,o in [(w,10),(10,4),(4,2),(4,2),(10,2),(4,2),(w,4)]]
class Layer:
    def __init__(self,w):
        self.w=w.copy();self.M=np.eye(len(w));self.history=[]
        self.P=np.eye(w.shape[1])
    def lock(self,mode,true,random):
        if mode=='open':return
        Q={'random':random,'true':np.linalg.qr(true)[0]}.get(mode)
        if Q is None:Q=np.linalg.eigh(sum(self.history))[1][:,-2:]
        self.P-=Q@Q.T
    def send(self,e,quant):
        f=(e@self.w.T)/max(1,(self.w**2).sum())
        return np.sign(f)*np.sqrt((f**2).mean(1,keepdims=True)) if quant else f
    def update(self,x,e):
        self.history=(self.history+[e.T@e/len(e)])[-8:]
        self.M+=(x.T@x/len(x)-self.M)/8
        d=np.linalg.solve(self.M+.1*np.eye(len(self.w)),x.T@e/len(x))
        self.w+=.16*d@self.P

class Stack:
    def __init__(self,par,j):
        self.j=j;self.par=par
        self.layers=[Layer(w) for w in (par[:2] if j!=7 else [par[-1]])]
        self.readers=[Layer(w) for w in par[2:4]]
    def matrix(self):
        W=self.layers[-1].w@self.readers[0].w
        return self.layers[0].w@W if len(self.layers)>1 else W
    def lock(self):
        true=self.readers[0].w
        for i,L in enumerate(self.layers[::-1]):
            keep=self.j not in (1,2+i)
            L.lock({4:'true',5:'random'}.get(self.j,'traffic') if keep else 'open',true,self.par[5-i])
            true=L.w@true
    def predict(self,x):
        vals=[x]
        for L in self.layers:vals.append(vals[-1]@L.w)
        return vals,np.column_stack([vals[-1]@r.w for r in self.readers])
    def update(self,vals,y,p,r):
        layers=self.layers+[self.readers[r]]
        f=[np.sign(y-p[:,2*r:2*r+2])]
        for l in layers[:0:-1]:f.insert(0,l.send(f[0],self.j==6))
        for l,x,e in zip(layers,vals,f):l.update(x,e)

