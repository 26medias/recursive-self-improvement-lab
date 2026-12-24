"""Held-out replication and dimension-correction intervention."""
from experiment import *
import csv
def transfer():
    rng=np.random.default_rng(980643)
    f=founders(rng,N)
    p=founders(rng,N)
    dev=streams(rng,(N,2))
    school=streams(rng,(N,2))
    exam=streams(rng,N)
    home,_=load('home')
    lab,_=load('reschool')
    home[:,1:]=np.nan
    lab[:,1:]=np.nan
    save=dict(founders=f,pupils=p,dev=dev,school=school,exam=exam)
    choices={'founder':(f,TUTOR),'copy80':(f,180),'copy95':(f,195),'elite':(f,CEM)}
    def record(name,c,s):
        save[name+'-codes']=c
        save[name+'-training']=s
        choices[name]=(c[:,-1],TUTOR)
    for name,m in [('live',LIVE),('frozen',FROZEN),('scaled',6),('scaled-frozen',7),('elite-trained',CEM)]:
        record(name,*evolve(home,32,dev,f,m,reps=R))
    for name,(tutor,mode) in list(choices.items()):
        record('by-'+name,*evolve(lab,8,school,p,mode,tutor,reps=R))
        if name in ['live','founder']:
            record('by-mixed-'+name,*evolve(lab,8,school,p,8,tutor,reps=R))
    test,_=load('challenge')
    val={}
    for name,(code,mode) in choices.items():
        a=assess(test,exam,code,mode,reps=32).reshape(N,4,3,6,4).mean(2)
        val[name]=a[:,:,:,2].mean((1,2))*100
        save[name+'-exam']=a.mean(2)
    np.savez_compressed(OUT/'transfer.npz',**save)
    rng=np.random.default_rng(19043)
    boots=rng.multinomial(N,np.full(N,1/N),size=10000)/N
    with open(OUT/'transfer.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['first','second','measure','first_mean','second_mean','difference','lower','upper'])
        for a,b in [('copy80','copy95'),('by-copy95','by-copy80'),('by-mixed-live','by-live'),
                    ('by-mixed-live','by-mixed-founder'),('scaled','live'),('scaled','scaled-frozen'),
                    ('live','frozen'),('by-live','by-founder'),('live','founder'),('scaled','elite-trained'),
                    ('by-mixed-live','by-elite'),('scaled','elite'),('live','elite'),('by-mixed-live','by-copy95')]:
            pairs=[('exam',val[a],val[b])]
            if a+'-training' in save and b+'-training' in save:
                pairs.append(('training',save[a+'-training'][:,-1]*100,save[b+'-training'][:,-1]*100))
            for status,x,y in pairs:
                d=x-y
                lo,hi=np.quantile(boots@d,[.025,.975])
                w.writerow([a,b,status,x.mean(),y.mean(),d.mean(),lo,hi])
                print('%17s vs %-17s %-8s %.4f %.4f %+7.4f [%+.4f,%+.4f]'%(a,b,status,x.mean(),y.mean(),d.mean(),lo,hi))
if __name__=='__main__':transfer()
