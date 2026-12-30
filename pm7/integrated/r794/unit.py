import numpy as np
from pm7.integrated.r793.unit import Fit
class Wide(Fit):
    def __init__(self,n):
        self.n=0;self.x=np.zeros(n);self.y=self.x.copy();self.xx=self.x.copy();self.yy=self.x.copy();self.xy=np.zeros((n,n))
    def mapping(self):
        n=max(self.n,1)
        r=(self.xy-np.outer(self.x,self.y)/n)/np.sqrt(np.maximum(np.outer(self.xx-self.x**2/n,self.yy-self.y**2/n),1e-12))
        return np.where(r.max(0)>.65,r.argmax(0),-1)

def fit(a,v):
    f=[Wide(v.shape[-1]) for _ in range(5)]
    for walk,views in zip(a,v):
        for j,key in enumerate(walk):f[key].add(views[j],views[j+1])
    return np.stack([b.mapping() for b in f])

def simple_merge(maps):
    n=maps.shape[1];members=[];by={};group=[]
    for m in maps:
        keys=list(zip(np.flatnonzero(m>=0),m[m>=0]))
        hits={}
        for key in keys:
            for i in by.get(key,()):hits[i]=hits.get(i,0)+1
        for i in sorted(h for h in hits if hits[h]>=2):
            prev=members[i];common=(prev>=0)&(m>=0)
            if (prev[common]==m[common]).all():
                for key in keys:
                    if prev[key[0]]<0:by.setdefault(key,[]).append(i)
                prev[:]=np.maximum(prev,m)
                break
        else:
            i=len(members);members.append(m.copy())
            for key in keys:by.setdefault(key,[]).append(i)
        group.append(i)
    return np.stack(members),np.array(group)

def compile_maps(m,h):
    levels=[];counts=[]
    while h>1:
        n=len(m);comp=np.column_stack([m,-np.ones(n,int)])[:,m].reshape(n*n,-1)
        m,g=merge(comp);levels.append(g.reshape(n,n))
        counts.append([n*n,len(m),m.size,(m>=0).sum()]);h//=2
    return levels,m,np.array(counts)

def merged(p,levels,m):
    for g in levels:p=g[p[...,::2],p[...,1::2]]
    return m[p[...,0]]

def chain(p,m,cancel=False):
    n=m.shape[1];eye=np.arange(n)
    ext=np.vstack([m,eye]);ext=np.column_stack([ext,-np.ones(len(ext),int)])
    if cancel:
        back=ext[:len(m),m]
        inv=(((back<0)|(back==eye)).all(2)&((back>=0).sum(2)>=2))
        q=np.full_like(p,len(m))
        for seq,dest in zip(p.reshape(-1,p.shape[-1]),q.reshape(-1,p.shape[-1])):
            stack=[]
            for key in seq:
                if stack and inv[stack[-1],key]:stack.pop()
                else:stack.append(key)
            dest[:len(stack)]=stack
        p=q
    out=np.broadcast_to(eye,p.shape[:2]+(n,))
    for b in p.transpose(2,0,1)[::-1]:out=ext[b[:,:,None],out]
    return out

# Exact greedy order. Bit sets reject classes with any conflicting assignments.
import ctypes,functools,tempfile,subprocess,os
@functools.lru_cache(None)
def compiled():
    with tempfile.TemporaryDirectory() as d:
        path=os.path.join(d,'merge.so')
        subprocess.run([os.environ.get('CXX','c++'),'-O3','-std=c++17','-shared','-fPIC','-x','c++','-','-o',path],input=r'''
#include <vector>
#include <cstdint>
#include <algorithm>
#include <numeric>
extern "C" int fast(int N,int W,const uint8_t *x,uint8_t *out,int *classes){
  using bits=uint64_t;
  int stride=(N+63)/64;
  std::vector<bits> known(W*stride);
  std::vector<std::vector<bits>> hit(W*W);
  std::vector<int> indices(W),freq(W),order(W);
  std::vector<bits*> same(W),used(W);
  std::iota(order.begin(),order.end(),0);
  int size=0;
  for(int t=0;t<N;t++,x+=W){
    if(t%1024==0)std::sort(order.begin(),order.end(),[&](int i,int j){return freq[i]>freq[j];});
    int count=0,best=size;
    for(int k:order)if(x[k]!=255){
      indices[count]=k;
      auto &h=hit[k*W+x[k]];
      if(h.empty())h.resize(stride);
      same[count]=h.data();
      used[count]=known.data()+k*stride;count++;
    }
    for(int b=0;b*64<size && best==size;b++){
      bits ok=~bits(0);
      for(int j=0;j<count && ok;j++)
        ok&=~used[j][b]|same[j][b];
      while(ok){
        int i=b*64+__builtin_ctzll(ok);if(i>=size)break;
        int matches=0;
        for(int r=0;r<count && matches<2;r++)matches+=out[i*W+indices[r]]!=255;
        if(matches>=2){best=i;break;}
        ok&=ok-1;
      }
    }
    classes[t]=best;
    if(best==size)size++;
    uint8_t *y=out+best*W;
    for(int j=0;j<count;j++){
      int k=indices[j];
      if(y[k]==255){
        y[k]=x[k];freq[k]++;
        bits bit=bits(1)<<(best%64);
        used[j][best/64]|=bit;same[j][best/64]|=bit;
      }
    }
  }
  return size;
}
''',text=True,check=True)
        fn=ctypes.CDLL(path).fast
        fn.argtypes=[ctypes.c_int,ctypes.c_int]+[ctypes.c_void_p]*3
        fn.restype=ctypes.c_int
        return fn

def merge(maps):
    if len(maps)<40:return simple_merge(maps)
    N,W=maps.shape
    assert W<255 and N*W<2**31 and maps.min()>=-1 and maps.max()<W
    x=np.ascontiguousarray(maps,dtype=np.uint8)
    y=np.full_like(x,255);idx=np.empty(N,dtype=np.int32)
    size=compiled()(N,W,x.ctypes.data,y.ctypes.data,idx.ctypes.data)
    out=y[:size].astype(int);out[out==255]=-1
    return out,idx

