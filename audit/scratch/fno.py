from h import *
W=[traj('test',i) for i in range(4)]
for nm,a,b in [('laminar 0-70',0,70),('100-200',100,200),('turb 300-500',300,500)]:
    x=jnp.concatenate([w[a:b:5] for w in W]); y=jnp.concatenate([w[a+1:b+1:5] for w in W]); d=y-x
    print(nm,'persist rmse',float(jnp.sqrt((d**2).mean())))
    E=[]
    for s in (0,1,2,3,7,4,5,6):
        m=fm(s).model; p=jnp.concatenate([eqx.filter_vmap(m)(x[i:i+10]) for i in range(0,x.shape[0],10)]); e=p-y;E.append(np.asarray(e).ravel())
        print('  seed',s,'1step rmse',round(float(jnp.sqrt((e**2).mean())),4),'corr delta',round(float(jnp.corrcoef((p-x).ravel(),d.ravel())[0,1]),3),'slope',round(float(((p-x)*d).sum()/(d**2).sum()),3))
    C=np.corrcoef(np.stack(E[:5])); print('  error corr between 5 FNOs\n',C.round(2)); g=np.stack(E[:5]).mean(0); print('  mean-of-5 rmse',np.sqrt((g**2).mean()))
x=W[0][20]; k=jax.random.PRNGKey(0)
for s in (0,1,2,3,7):
    m=fm(s).model; n=jax.random.normal(k,(128,128)); e=m(x+.3*n)-m(x); print('seed',s,'response gain to white noise',float(e.std()/.3))
nf=fm('num'); print('solver gain to white noise',float((nf.advance((x+.3*n)[None],k)-nf.advance(x[None],k)).std()/.3))
# spectrum tail
for nm,f in [('test t=40',W[0][40]),('test t=400',W[0][400]),('ood t=40',traj('ood')[40])]:
    h=jnp.abs(jnp.fft.fft2(f))**2; q=jnp.fft.fftfreq(128,1/128); K=jnp.sqrt(q[:,None]**2+q[None]**2); z=[float(h[(K>=l)&(K<l+8)].sum()/h.sum()) for l in range(0,88,8)]; print(nm,'enstrophy by 8-wide shell',np.round(z,4))
