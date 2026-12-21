from h import *
import noda.physics.residual as R, dataclasses
from noda.eval.ood import _roc
A,B=fm('num'),fm(0); pc=physics_config_from_cfg(cfg); a,b=tap(SI)
orig=R.nonlinear_term
from noda.physics.solver import make_ensemble_advance
Aood=NumericalForwardModel(ensemble_advance_fn=make_ensemble_advance(dataclasses.replace(pc,reynolds_number=4000.,forcing_wavenumber=8),20))
def res(x,y,sign):
    R.nonlinear_term=orig if sign<0 else (lambda *q:-orig(*q)); v=float(R._residual_terms(x.mean(0),y.mean(0),pc,.014)); R.nonlinear_term=orig; return v
def go(tr,T,prot=None,pstart=0,seed=0,infl=1.):
    ki,ko,kd=jax.random.split(derive_key(seed,KeyPurpose.BENCHMARK,400),3); x=initialize_ensemble(ki,tr[0],20,1.)
    r1,r2,inn,rm,sp=[],[],[],[],[]
    for t in range(T):
        y=B.advance(x,kd); r1.append(res(x,y,-1)); r2.append(res(x,y,1))
        o=tr[t+1].reshape(-1)[SI]+.1*jax.random.normal(jax.random.fold_in(ko,t),(200,))
        inn.append(float(jnp.sqrt(jnp.mean((o-y.mean(0).reshape(-1)[SI])**2))))
        if prot is not None and t>=pstart: y=prot.advance(x,kd)
        x=enkf_analysis(y,o,SI,.1,infl,a,b,jax.random.fold_in(kd,t)); rm.append(float(jnp.sqrt(jnp.mean((x.mean(0)-tr[t+1])**2)))); sp.append(float(jnp.sqrt(x.var(0,ddof=1).mean())))
    return map(np.array,(r1,r2,inn,rm,sp))
te,te1,oo=traj('test'),traj('test',1),traj('ood'); lab=np.arange(100)>=65
def rep(n,tr,prot=None):
    r1,r2,i,rm,sp=go(tr,100,prot,65); s=slice(30,100); L=lab[s]
    print(n,'\n  AUC repo-res %.4f fixed-res %.4f innov %.4f  relabel(+1) repo %.4f'%(_roc(r1[s],L)[2],_roc(r2[s],L)[2],_roc(i[s],L)[2],_roc(np.delete(r1[s],35),np.delete(L,35))[2]),
    '\n  repo-res pre',r1[[30,50,64,65]].round(2),'post',r1[[66,68,75,99]].round(2),'| fixed pre',r2[[30,50,64,65]].round(2),'post',r2[[66,68,75,99]].round(2),'\n  innov pre/post',i[64].round(2),i[65].round(2),i[99].round(2),'rmse pre/post mean',rm[30:65].mean().round(3),rm[65:].mean().round(3),'last',rm[-1].round(3),'spread pre/last',sp[64].round(3),sp[-1].round(3),'field rms post',float(jnp.sqrt((tr[66:101]**2).mean())),flush=True)
sp=lambda post:jnp.concatenate([te[:66],post])
rep('REPO: test0->OOD',sp(oo[1:36]))
rep('NULL same regime, turbulent frames test1[350:]',sp(te1[350:385]))
rep('NULL same regime test1[200:] ',sp(te1[200:235]))
rep('NULL same regime same phase test1[66:101]',sp(te1[66:101]))
rep('fallback w/ training-regime solver',sp(oo[1:36]),A)
rep('fallback w/ TRUE OOD-regime solver',sp(oo[1:36]),Aood)
r1,r2,i,rm,s=go(te,480)
for al in (0,):
    c=slice(30,50); e=r1[c].mean(); m=3*r1[c].std(); fires=0;F=[]
    for t in range(30,480):
        f=r1[t]>e+m; F.append(f)
        if not f: e=.1*r1[t]+.9*e
    F=np.array(F); print('LONG in-dist run 30..480: repo trigger false alarms',F.sum(),'/',len(F),'first at cycle',30+int(np.argmax(F)) if F.any() else None)
print(' t','repo-res','fixed','rmse','spread'); 
for t in range(0,480,30): print(t,r1[t].round(2),r2[t].round(2),rm[t].round(3),s[t].round(3))
