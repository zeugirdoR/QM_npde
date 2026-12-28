"""Make an anisotropic example. All panels share noise and intensity units."""
from pathlib import Path
import os
os.environ.setdefault('MPLCONFIGDIR',str(Path.cwd()/'matplotlib_tmp'))
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap
from scipy.special import jv
import numpy as np
from numpy import pi
from numpy.polynomial.legendre import leggauss
rng=np.random.default_rng(2587)
mu=np.array([[.87,.5],[-.87,-.5]])
p=np.array([.52,.48])
s=.63
# Exact mixture norms from integrals of products of Gaussian densities.
A=B=D=0.
for x,a in zip(mu,p):
    D+=a*(x@x+2*s*s)
    for y,b in zip(mu,p):
        dist=(x-y)@(x-y)
        c=a*b*np.exp(-dist/(4*s*s))/(4*pi*s*s)
        A+=c*(s*s-dist/4)/s**4
        B+=c*((x+y)@(x+y)/4+s*s)
print('Gradient, weighted square, and ordinary second moment',A,B,D)
assert A<=9.5/(4*pi) and B<=2/(4*pi) and D<=2
n=40000; v=.002; K=5.1; L=10
u=rng.uniform(0,2*pi,n)
X=mu[rng.choice(2,size=n,p=p)]+s*rng.normal(size=(n,2))
z=np.cos(u)*X[:,0]+np.sin(u)*X[:,1]+np.sqrt(v)*rng.normal(size=n)
# Fourier coefficients in the complex angular basis, including parity.
rho,weights=leggauss(72)
rho=(rho+1)*K/2
weights*=rho*K/(4*pi)
indices=np.arange(L+1)
F=np.exp(-1j*u[:,None]*indices)
A=np.empty((len(rho),len(indices)),complex)
arg=rho[:,None]*z
A[:,::2]=np.cos(arg)@F[:,::2]
A[:,1::2]=1j*(np.sin(arg)@F[:,1::2])
A*=np.exp(v*rho[:,None]**2/2)/n
axis=np.linspace(-3,3,241)
x,y=np.meshgrid(axis,axis)
rr=np.hypot(x,y)
angle=np.arctan2(y,x)
rv=np.linspace(0,4.3,1201)
full=np.zeros_like(x)
for m in indices:
    radial=jv(m,rv[:,None]*rho)@(weights*A[:,m]*(-1j)**m)
    full+=(1 if m==0 else 2)*(np.interp(rr,rv,radial)*np.exp(1j*m*angle)).real
    if m==0:
        radialonly=full.copy()
truth=sum(a*np.exp(-((x-m[0])**2+(y-m[1])**2)/(2*s*s))/(2*pi*s*s) for a,m in zip(p,mu))
# A loss check on the display square, with no clipping or renormalization.
def ise(t):
    return np.trapz(np.trapz((t-truth)**2,x=axis,axis=1),x=axis)
print('Directions retained and directions erased, square ISE',ise(full),ise(radialonly))
assert ise(full)<ise(radialonly)/10
# Independent risk check in Fourier space. Integrate the true characteristic
# function over angles instead of assuming any Gaussianity of the estimates.
th=np.arange(512)*2*pi/512
true_chi=np.exp(-.5*s*s*rho[:,None]**2)*sum(a*np.exp(1j*rho[:,None]*(m[0]*np.cos(th)+m[1]*np.sin(th))) for a,m in zip(p,mu))
Fc=A@np.exp(1j*indices[:,None]*th)
Fc+=(((-1.)**indices[1:])*A[:,1:].conj())@np.exp(-1j*indices[1:,None]*th)
for data in (Fc,A[:,0,None]):
    print('In-band integrated squared Fourier error',weights@np.mean(abs(data-true_chi)**2,axis=1))
cmap=LinearSegmentedColormap.from_list('density',['#fbf9f1','#c1e8d9','#4ab4a6','#067374','#123a59'])
fig,ax=plt.subplots(1,3,figsize=(9.15,3.35))
fig.subplots_adjust(left=.041,bottom=.21,right=.99,top=.855,wspace=.17)
for panel,data,lab in zip(ax,[truth,full,radialonly],['Source density','Directions retained','Directions erased']):
    im=panel.imshow(data,cmap=cmap,origin='lower',extent=(-3,3,-3,3),vmin=0,vmax=.22,interpolation='bilinear')
    panel.set_title(lab,size=12,pad=8,color='#17394e')
    panel.set_xticks([-2,0,2]);panel.set_yticks([-2,0,2])
    panel.tick_params(colors='#466066',labelsize=9,length=2)
    for s1 in panel.spines.values():
        s1.set_color('#abbdbe')
cb=fig.colorbar(im,cax=fig.add_axes([.31,.06,.40,.034]),orientation='horizontal',ticks=[0,.05,.1,.15,.2])
cb.ax.tick_params(labelsize=8,length=2,pad=2,colors='#466066')
cb.outline.set_visible(False)
fig.savefig('directions.png',dpi=220,bbox_inches='tight',pad_inches=.04)
