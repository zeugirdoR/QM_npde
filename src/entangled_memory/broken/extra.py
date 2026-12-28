"""Length sweep and site-asymmetry witness, separate from the n=64 table."""
from broken import streams, evolve, observables
print('K n stream ones mean_Z chi8_vs16_mean_Z_gap site_Z_range peak_final_entropy chi8_TV_bound chi16_TV_bound')
for n in (8,32,64,128,256):
    K=64
    for name,bits in streams(n).items():
        if name not in ('ones','biased'):continue
        z=[]
        for cap in (8,16):
            A,stats=evolve(K,bits,cap)
            Z,E=observables(A,n)
            z.append((Z.mean(),stats['tv_bound']))
        print(K,n,name,sum(bits),'%.10g %.3g %.6g %.6g %.4g %.4g'%(Z.mean(),abs(z[0][0]-z[1][0]),max(Z)-min(Z),max(E),z[0][1],z[1][1]))
