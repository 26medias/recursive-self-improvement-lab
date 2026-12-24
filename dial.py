"""Exploratory. Choose a one-scalar copy rule using home performance only."""
from experiment import *
import json,csv
def run_dial():
    start=np.load(OUT/'starts.npz')
    rates=[*range(50,96,5),98,99,100]
    row=[]
    home,_=load('home')
    school,_=load('school')
    home[:,1:]=np.nan
    school[:,1:]=np.nan
    for offset in [100,200]:
        for p in rates:
            m=offset+p
            direct=assess(home,start['dev'][:,0],start['founders'],m,reps=4)[...,0].mean((1,2))
            codes,scores=evolve(school,8,start['school'],start['pupils'],m,reps=4)
            row.append((m,direct.mean(),scores[:,-1].mean(),codes[:,-1]))
    best=max(row,key=lambda x:x[1])[0]
    bestteacher=max(row,key=lambda x:x[2])[0]
    print('chosen by home',best,'by school training',bestteacher,flush=True)
    away,_=load('away')
    exam=np.load(OUT/'exam.npz')
    baselines=[exam[k][:,:,0,2].mean(1) for k in ['live32','pupil-live32-8']]
    data={}
    out=[]
    for m,home_score,school_score,pupil in row:
        measures=[assess(away,start['exam'],start['founders'],m,reps=32),
                  assess(away,start['exam'],pupil,reps=32)]
        both=np.array([x[...,2].mean((1,2)) for x in measures])
        data[str(m)]=both
        out.append([m,home_score*100,school_score*100,*(both.mean(1)*100)])
    np.savez_compressed(OUT/'dial.npz',**data)
    with open(OUT/'dial.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['mode','home','school','direct','pupil'])
        w.writerows(out)
    rng=np.random.default_rng(48481)
    b=rng.multinomial(N,np.full(N,1/N),size=10000)/N
    for key in [best,bestteacher]:
        delta=(data[str(key)]-baselines)*100
        print(key,'difference from live direct / pupil',delta.mean(1),np.quantile(b@delta.T,[.025,.975],axis=0))
    print(np.round(out,4))
if __name__=='__main__':run_dial()
