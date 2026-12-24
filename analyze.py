"""Compute contrasts at the independent randomization unit, the family."""
import csv,json
from experiment import *

DATA=['digits','wine','iris']
METRICS=['validation','validation_accuracy','test','accuracy','last_validation','last_validation_accuracy','last_test','last_accuracy']
def analyze():
    with np.load(OUT/'exam.npz') as f:
        values={name:f[name].reshape(N,3,8)*100 for name in f.files}
    means={name:np.concatenate((a.mean(1,keepdims=True),a),axis=1) for name,a in values.items()}
    summary={key:a.mean(0).tolist() for key,a in means.items()}
    with open(OUT/'means.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['condition','dataset',*METRICS])
        for k,rows in summary.items():
            for d,row in zip(['all',*DATA],rows):w.writerow([k,d,*row])
    comparisons=[
        ('live32','live0'),('pupil-live32-8','pupil-live0-8'),
        ('live32','frozen32'),('pupil-live32-8','pupil-frozen32-8'),
        ('live32','random32'),('live32','elite32'),('live32','flip32'),
        ('live32','random'),('live32','elite'),('live32','flip'),
        ('pupil-live32-8','pupil-random-8'),('pupil-live32-8','pupil-elite-8'),
        ('pupil-live32-8','pupil-flip-8'),('pupil-live32-8','pupil-start'),
        ('live32','live1'),('live32','live8'),('pupil-live32-8','pupil-live1-8')]
    rng=np.random.default_rng(48481)
    boots=rng.multinomial(N,np.full(N,1/N),size=10000)/N
    out={}
    with open(OUT/'contrasts.csv','w') as f:
        w=csv.writer(f,lineterminator='\n')
        w.writerow(['a','b','dataset','measure','difference','lower','upper','wins','ties','losses'])
        for a,b in comparisons:
            diff=means[a]-means[b]
            lo,hi=np.quantile((boots@diff.reshape(N,-1)).reshape(len(boots),4,8),[.025,.975],axis=0)
            d=diff.mean(0)
            out[a+' vs '+b]=np.stack([d,lo,hi],-1).tolist()
            for i,label in enumerate(['all',*DATA]):
                for j,m in enumerate(METRICS):
                    v=diff[:,i,j]
                    w.writerow([a,b,label,m,d[i,j],lo[i,j],hi[i,j],sum(v>0),sum(v==0),sum(v<0)])
            print('%19s vs %-18s  %+7.4f [%+7.4f, %+7.4f]'%(a,b,d[0,2],lo[0,2],hi[0,2]))
    curves={}
    for name in [*ARMS,*['pupil-'+arm for arm in ['live0','live32','frozen32',*BASE]]]:
        with np.load(OUT/(name+'.npz')) as f:curves[name]=(f['scores'].mean(0)*100).tolist()
    with open(OUT/'summary.json','w') as f:
        json.dump(dict(means=summary,contrasts=out,training=curves),f,separators=(',',':'),allow_nan=False)
    for k in ['live0','live1','live2','live4','live8','live16','live32','frozen32',*BASE,'pupil-start','pupil-live0-8','pupil-live32-8']:
        print('%20s'%k,np.round(summary[k][0],4)[[0,2,7]])
if __name__=='__main__': analyze()
