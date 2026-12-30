from pathlib import Path
import sys,json,numpy as np
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parents[1]))
from pm7.correction_v1 import evaluate
N=458752
def source():
    return np.frombuffer((here.parent/'223/corpus.txt').read_bytes()[:N]+(here/'code.txt').read_bytes(),np.uint8)
def run(reset):
    data=source()[N*reset:]
    err,c,examples=evaluate(data,set(range(8192,len(data)//8,8192)))
    slow=((err.mean(1)[:,None,:]-c)**2).mean(2)
    fast=np.stack([((err-c[:,i,None])**2).mean((1,2)) for i in range(7)],1)
    log=np.stack([fast,slow],2).reshape(-1,256,7,2).mean(1)
    windows=log.reshape(-1,7,32,7,2).mean(2)
    scores=windows[:,1:].mean(1)
    flags=(windows[:,1:,:,0]<windows[:,1:,6:7,0]).sum(1)
    gates=((scores[:,:,0]<=.995*scores[:,6:7,0])&(scores[:,:,1]<=.95*scores[:,5:6,1])&(flags>=5)).all(0)
    timing=bool(np.all(scores[:,0,1]<=.97*scores[:,2:4,1].min(1)))
    return dict(reset=reset,examples=examples,log=log,windows=windows,score=scores,flags=flags,gates=gates,timing=timing,passes=bool(gates[0] and timing),joint=bool(gates[1]),history=bool(gates[4]))
if __name__=='__main__':
    rows=[run(i) for i in (0,1)]
    (here/'results.json').write_text(json.dumps(rows,default=lambda x:x.tolist(),allow_nan=False))
