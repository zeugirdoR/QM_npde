// Optional accelerator. Rows are retained B addresses, each holding D values of A.
#include <cstddef>
#include <algorithm>
#include <cmath>
extern "C" void ho_sparse(int m,int count,int n,double z,const int* ix,const int* targets,
            const int* dest,const int* terms,const double* src,const double* u,const double* c,
            const double* s,double* R,double* C,double* y) {
    const int D=1<<m;
    std::copy(u,u+D,R);
    for(int j=0;j<count;j++) std::copy_n(src+size_t(j)*D,D,C+size_t(dest[ix[j]])*D);
    for(int i=0;i<m;i++) {
        const int h=(i+1)%m,l=1<<i,r=1<<h,low=std::min(l,r),high=std::max(l,r);
        const int masks[4]={0,l,r,l+r};
        // Twenty nonzero signed entries of the two-site cubic generator.
        for(int k=0;k<20;k++) {
            const int* a=terms+5*k;
            const int oldA=masks[a[0]],oldB=masks[a[1]],newA=masks[a[2]],newB=masks[a[3]];
            const double mul=z*a[4];
            if(!oldA) {
                double* out=R+size_t(1+(newA==l?i:h))*D;
                for(int b=0;b<D;b+=2*high)for(int b0=b;b0<b+high;b0+=2*low){
                    #pragma omp simd
                    for(int p=0;p<low;p++) out[b0+newB+p]+=mul*u[b0+oldB+p];
                }
            }
            for(int j=0;j<count;j++) if((ix[j]&(l+r))==oldB) {
                const double* x=src+size_t(j)*D+oldA;
                double* out=C+size_t(dest[ix[j]^oldB^newB])*D+newA;
                for(int b=0;b<D;b+=2*high)for(int b0=b;b0<b+high;b0+=2*low){
                    #pragma omp simd
                    for(int p=b0;p<b0+low;p++) out[p]+=mul*x[p];
                }
            }
        }
    }
    for(int j=0;j<n;j++) {
        auto v=C+size_t(j)*D;
        for(int k=0;k<=m;k++) {
            auto& a=R[size_t(k)*D+targets[j]];
            v[k==0?0:1<<(k-1)]+=a;
            a=0.;
        }
        for(int h=D/2;h>0;h/=2) {
            for(int k=h;k<D;k+=2*h) {
                const double a=v[k-h],b=v[k];
                v[k-h]=c[k]*a-s[k]*b;
                v[k]=s[k]*a+c[k]*b;
            }
        }
        #pragma omp simd
        for(int k=0;k<D;k++) y[k]+=v[k]*v[k];
    }
}
