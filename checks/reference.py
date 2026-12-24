"""Export exact validation and test trajectories for 1,536 browser challenges."""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from experiment import *
s=np.load(OUT/'starts.npz')['exam'].astype(np.uint64)
table,_=load('away')
codes=np.load(OUT/'live.npz')['codes'][:,-1]
data=[]
for task in range(3):
    if task:
        for _ in range(4*32):s=(1664525*s+1013904223)%(2**32)
    a=assess(table[4*task:4*task+1],s.astype(np.uint32),codes,reps=1)
    data.append(a[:,0,:,::2].tolist())
(ROOT/'scratch').mkdir(exist_ok=True)
(ROOT/'scratch'/'reference.json').write_text(json.dumps(data))
