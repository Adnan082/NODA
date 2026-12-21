import numpy as np, pathlib
from noda.utils.io import load_trajectory
D=pathlib.Path('data')
def ld(s):return np.stack([load_trajectory(p)[0] for p in sorted((D/s).glob('*.npz'))])
for s in ['train','val','test','ood']:
    x,m=load_trajectory(D/s/'traj_0000.npz'); print(s,x.shape,x.dtype,m)
tr=ld('train');te=ld('test');oo=ld('ood')
clim=tr.mean((0,1)); print('train clim mean rms',np.sqrt((clim**2).mean()),'overall std',tr.std())
for n,d in [('train',tr),('test',te),('ood',oo)]:
    r=np.sqrt(((d-clim)**2).mean((2,3))); z=np.sqrt((d**2).mean((2,3)))
    print(n,'rms field / clim-rmse by frame (mean over traj)')
    for t in [0,10,35,70,100,200,300,400,500]:
        f=np.abs(np.fft.rfft2(d[:,t]))**2; tot=f.copy(); tot[...,1:64]*=2; k4=tot[:,0,4]if 0 else (tot[:,0,4]); k4b=tot[:,4,0]+tot[:,-4,0];k8=tot[:,0,8]
        print(t,'rms',z[:,t].mean().round(3),'climRMSE',r[:,t].mean().round(3),'per traj',r[:,t].round(2)[:4],'frac var in forcing mode k4',(k4/tot.sum((1,2))).mean().round(3),(k4b/tot.sum((1,2))).mean().round(3),'k8',(k8/tot.sum((1,2))).mean().round(3))
t0=te[0]
print('test0 clim rmse at 70',np.sqrt(((t0[70]-clim)**2).mean()),'time-matched clim', np.sqrt(((t0[70]-tr[:,70].mean(0))**2).mean()),'mean over 1..70',np.sqrt(((t0[1:71]-clim)**2).mean()), 'time matched', np.sqrt(((t0[1:71]-tr[:,1:71].mean(0))**2).mean()))
print('persistence from frame0 at 70',np.sqrt(((t0[70]-t0[0])**2).mean()),'1-cycle persistence',np.sqrt(((t0[1:71]-t0[:70])**2).mean()))
for i in range(4): print('test',i,'timematched clim @70',np.sqrt(((te[i,70]-tr[:,70].mean(0))**2).mean()))
print('dup check min pairwise train/test frame0', min(np.sqrt(((a[0]-b[0])**2).mean()) for a in tr for b in te))
