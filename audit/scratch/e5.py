from h import *
A,B,D=fm('num'),fm(0),fm('multi')
for i in (1,2,3):
    w=traj('test',i); show(f'traj{i} A .76',run(A,w,infl=.76,off=0)); show(f'traj{i} B .76',run(B,w,infl=.76,off=1)); show(f'traj{i} B 1.0',run(B,w,infl=1.,off=100))
w=traj('test')
for k in (1,2):
    si=generate_sensor_indices(jax.random.PRNGKey(k),(128,128),200); show(f'mask{k} B 1.0',run(B,w,infl=1.,off=100,si=si))
# turbulent window
for n,f in (('A',A),('B',B),('D',D)):
    show(f'TURB@300 {n} 1.0',run(f,w,start=300,infl=1.,off=0)); show(f'TURB@300 {n} .76',run(f,w,start=300,infl=.76,off=0)); show(f'TURB@300 {n} free',run(f,w,start=300,off=0,da=False))
