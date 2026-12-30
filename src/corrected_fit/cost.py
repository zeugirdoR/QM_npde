from families import *
r=.8; T=np.linspace(-10,10,1601); W=phi(T)*(T[1]-T[0]); import families; families.T=T; families.W=W; print("limit of n E H^2 at the model: p/8 + l^2 |T(1-P)|^2/8;  universal cap |T|^2 = r^2/(1-r^2) = %.4f at r = %.2f"%(r*r/(1-r*r),r))
for fam,th in [("normal",(0,1)),("exponential",(1.,)),("gamma",(2.,1.)),("gamma",(8.,1.)),("weibull",(1.5,1.)),("beta",(2.,3.)),("student",(5.,0.,1.)),("logistic",(0.,1.))]:
    U=tangent(fam,th); print("%-12s %-14s p/8 %.4f  |T(1-P)|^2 %.4f  -> l=.5: %.4f  l=1: %.4f"%(fam,th,len(th)/8,e:=excess(U,r),len(th)/8+e/32,len(th)/8+e/8))
