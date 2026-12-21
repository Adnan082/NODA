from h import *
w=traj('test'); A,B,D=fm('num'),fm(0),fm('multi')
t,_=tap(SI); print('frac cells with any sensor taper>0',float((t.max(1)>0).mean()),'>0.1',float((t.max(1)>.1).mean()))
show('A repo .76',run(A,w,infl=.76,off=0)); show('B repo .76',run(B,w,infl=.76,off=1)); show('C repo 1.0',run(B,w,infl=1.,off=100))
rD=run(D,w,infl=.76,off=3); show('D repo .76',rD); print('D hist',rD['h'])
show('A 1.0',run(A,w,infl=1.,off=0)); show('D 1.0',run(D,w,infl=1.,off=3)); show('A free',run(A,w,off=0,da=False)); show('B free',run(B,w,off=1,da=False)); show('D free',run(D,w,off=3,da=False))
for i in (.7,.8,.85,.9,.95): show(f'A {i}',run(A,w,infl=i,off=0)); show(f'B {i}',run(B,w,infl=i,off=1)); show(f'D {i}',run(D,w,infl=i,off=3))
for i in (1.05,1.1): show(f'B {i}',run(B,w,infl=i,off=1)); show(f'A {i}',run(A,w,infl=i,off=0))
for s in (1,2,3,7): 
    f=fm(s); show(f'single FNO seed{s} .76',run(f,w,infl=.76,off=1)); show(f'single FNO seed{s} 1.0',run(f,w,infl=1.,off=1))
for s in range(3):
    show(f'A off0 noise-only re-seed {s} .76',run(A,w,infl=.76,off=200+s)); show(f'B reseed {s} .76',run(B,w,infl=.76,off=200+s))
