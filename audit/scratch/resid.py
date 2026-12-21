import jax,jax.numpy as jnp,numpy as np
jax.config.update('jax_enable_x64',True)
from noda.physics import solver as s, residual as R
from noda.utils.io import load_trajectory
import jax_cfd.spectral.utils as U
cfg=s.PhysicsConfig(128,2*np.pi,1000.,4,.1,7e-4); cfgO=s.PhysicsConfig(128,2*np.pi,4000.,8,.1,7e-4)
kx,ky,k2=s.wavenumbers(cfg)
w=jnp.asarray(load_trajectory('data/test/traj_0000.npz')[0],jnp.float64); wo=jnp.asarray(load_trajectory('data/ood/traj_0000.npz')[0],jnp.float64)
wh=jnp.fft.rfft2(w[40]); psi=-wh/k2; u=1j*ky*psi; v=-1j*kx*psi
back=1j*kx*v-1j*ky*u
print('curl(u_repo) vs w: corr',float(jnp.corrcoef(jnp.fft.irfft2(back).ravel(),(w[40]-w[40].mean()).ravel())[0,1]))
vs=U.vorticity_to_velocity(s.make_grid(cfg)); uu,vv=vs(wh)
print('repo u vs jax_cfd u corr',float(jnp.corrcoef(jnp.fft.irfft2(u).ravel(),jnp.fft.irfft2(uu).ravel())[0,1]))
orig=s.nonlinear_term
def fixed(*a): return -orig(*a)
def terms(a,b,c,dt,nl,fsign=1):
    h=jnp.fft.rfft2(a); d=(b-a)/dt
    parts=dict(dwdt=jnp.fft.rfft2(d),nl=nl(h,kx,ky,k2),visc=-s.laplacian(h,k2)/c.reynolds_number,drag=c.linear_drag*h,f=-fsign*s.forcing_hat(c))
    n=lambda x:float(jnp.linalg.norm(jnp.fft.irfft2(x)))
    return n(sum(parts.values()))/n(parts['dwdt']),{k:round(n(x)/n(parts['dwdt']),3) for k,x in parts.items()}
for nm,tr,c in [('test/trueRe',w,cfg),('ood under Re1000 k4',wo,cfg),('ood under own params',wo,cfgO)]:
    for t in [0,20,40,60,200,450]:
        a,p=terms(tr[t],tr[t+1],c,.014,orig); b,_=terms(tr[t],tr[t+1],c,.014,fixed); m,_=terms((tr[t]+tr[t+1])/2*0+tr[t],tr[t+1],c,.014,fixed,-1)
        print(nm,t,'repo sign',round(a,4),'| corrected',round(b,4),'| corrected+forcing flipped',round(m,4),p)
# one substep known answer, x64
st=s.make_step_fn(cfg); h0=jnp.fft.rfft2(w[200]); h1=st(h0)
print('1 substep repo',terms(w[200],jnp.fft.irfft2(h1),cfg,7e-4,orig)[0],'fixed',terms(w[200],jnp.fft.irfft2(h1),cfg,7e-4,fixed)[0])
