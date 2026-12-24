"""Run the locked experiment and save intermediate histories, seeds and paired outcomes."""
from engine import *
from time import monotonic

OUT=ROOT/'results'
G=[0,1,2,4,8,16,32]
P=[1,2,4,8]
N=512
R=4

def run():
    t=monotonic()
    rng=np.random.default_rng(83861)
    founders0=founders(rng,N)
    pupils0=founders(rng,N)
    dev=streams(rng,(N,2))
    school=streams(rng,(N,2))
    exam=streams(rng,N)
    np.savez_compressed(OUT/'starts.npz',founders=founders0,pupils=pupils0,dev=dev,school=school,exam=exam)
    home,_=load('home')
    home[:,1:]=np.nan
    def log(*args):print('%.2f s'%(monotonic()-t),*args,flush=True)
    champions={}
    for m,name in enumerate(ARMS):
        codes,scores=evolve(home,32,dev,founders0,m,reps=R)
        assert (np.diff(scores)>=0).all() and np.isfinite(scores).all()
        if m: assert np.array_equal(codes[:,:2],champions['live'][:,:2])
        champions[name]=codes
        np.savez_compressed(OUT/(name+'.npz'),codes=codes,scores=scores)
        log('home',name)
    tutors={f'live{g}':champions['live'][:,g] for g in G}
    tutors.update({arm+'32':champions[arm][:,32] for arm in ARMS[1:]})
    tutors.update({arm:np.zeros(N,dtype=np.uint64) for arm in BASE})
    lab,_=load('school')
    lab[:,1:]=np.nan
    students={}
    for name,tutor in tutors.items():
        mode=ARMS.index(name) if name in BASE else TUTOR
        codes,scores=evolve(lab,8,school,pupils0,mode,tutor,reps=R)
        assert (np.diff(scores)>=0).all() and np.isfinite(scores).all()
        if students:assert np.array_equal(codes[:,:2],students['live0'][:,:2])
        students[name]=codes
        np.savez_compressed(OUT/('pupil-'+name+'.npz'),codes=codes,scores=scores)
    log('all teaching complete')
    away,tasks=load('away')
    assert all(a.startswith(b) for a,b in zip(tasks,np.repeat(['digits','wine','iris'],4)))
    # Evaluate each unique (family, policy) just once. All policies in one family
    # see the same stream of uniforms for each external task.
    cases={}
    for arm,codes in champions.items():
        for g in G:cases[arm+str(g)]=codes[:,g]
    for name,codes in students.items():
        for g in P:cases['pupil-'+name+'-'+str(g)]=codes[:,g]
    cases['pupil-start']=pupils0
    keys=np.stack(list(cases.values()))
    ids=(np.arange(N,dtype=np.uint64)<<48)[None,:] | keys
    rows,reverse=np.unique(ids,return_inverse=True)
    reverse=reverse.reshape(keys.shape)
    log('unique family-policy pairs',len(rows))
    result=np.empty((len(rows),12,6,4),np.float64)
    for i in range(0,len(rows),4096):
        chunk=rows[i:i+4096]
        result[i:i+4096]=assess(away,exam[chunk>>48],chunk&((1<<48)-1),reps=32)
    # Store full per-family per-dataset means and round curves. All splits
    # are weighted equally within dataset. Columns follow the vault ordering.
    aggregates={}
    curves={}
    def collect(name,a):
        assert (np.diff(a[...,0],axis=2)>=-1e-10).all()
        a=a.reshape(N,3,4,6,4).mean(2)
        aggregates[name]=np.stack([a.mean(2),a[:,:,-1]],2)
        curves[name]=a.mean(0)
    for key,indices in zip(cases,reverse):
        collect(key,result[indices])
    for name in BASE:
        collect(name,assess(away,exam,founders0,ARMS.index(name),reps=32))
    np.savez_compressed(OUT/'exam.npz',**aggregates)
    np.savez_compressed(OUT/'rounds.npz',**curves)
    log('all external tests complete')
if __name__=='__main__': run()
