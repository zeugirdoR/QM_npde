// A logical site contains one physical excitation in two rails. Each row of the
// work array is one basis amplitude across several independent input columns.
#include <cmath>
#include <algorithm>
#include <vector>
#include <cstring>
static inline void mix(double* __restrict x,double* __restrict y,int n,double c,double s){
    #pragma omp simd
    for(int j=0;j<n;j++){
        double a=x[j],b=y[j]; x[j]=c*a-s*b;y[j]=s*a+c*b;
    }
}
static void apply_v(double* x,int m,int n,int L,const double* angles,int inverse){
    const int D=1<<m;
    for(int r=0;r<L;r++){
        int l=inverse?L-r-1:r;
        int alt=l&1;
        for(int stage=0;stage<2;stage++){
            if(stage==inverse){
                for(int k=0;k<m;k++){
                    int bit=1<<k;double angle=angles[l*m+k]*(inverse?-1.:1.);
                    double c=std::cos(angle),s=std::sin(angle);
                    for(int j=0;j<D;j+=2*bit)mix(x+(long)j*n,x+(long)(j+bit)*n,bit*n,c,s);
                }
            }else if(l+1<L){
                const unsigned int mask=alt?0xaaaaaaaa:0x55555555;
                for(unsigned int j=0;j<(unsigned int)D;j++)if(__builtin_parity((j&(j>>1))&mask)){
                    double* y=x+(long)j*n;
                    #pragma omp simd
                    for(int k=0;k<n;k++)y[k]=-y[k];
                }
            }
        }
    }
}
// Use column blocks so the repeated rotations are local in memory.
extern "C" void act(int m,int n,int L,int inverse,const double *angle,double *x){
    int D=1<<m;
    int width=std::min(64,std::max(8,65536/D));
    if(n<=width){apply_v(x,m,n,L,angle,inverse);return;}
    #pragma omp parallel for schedule(static)
    for(int b=0;b<n;b+=width){
        int w=std::min(width,n-b);
        std::vector<double> t((long)D*w);
        for(int k=0;k<D;k++)memcpy(t.data()+(long)k*w,x+(long)k*n+b,w*sizeof(double));
        apply_v(t.data(),m,w,L,angle,inverse);
        for(int k=0;k<D;k++)memcpy(x+(long)k*n+b,t.data()+(long)k*w,w*sizeof(double));
    }
}
