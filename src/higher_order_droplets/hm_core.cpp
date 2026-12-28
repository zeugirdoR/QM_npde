// Precompute all conditional B rows and only the overlaps used by a Haar path.
// No fitted data enter this compiled operator.
#include <algorithm>
#include <cmath>
#include <vector>
using namespace std;
static void make_row(int m,int k,const double *xi,const double* cs,const double* sn,double *z){
    int D=1<<m;
    for(int j=0;j<D;j++)z[j]=__builtin_parity(k&j)?-xi[j]:xi[j];
    for(int i=m-1;i>=0;i--){
        int h=1<<i;
        for(int base=0;base<D;base+=h*2) {
            int half=h==1?1:h/2;
            for(int off=0;off<h;off+=half){
                double c=cs[off>0],s=sn[off>0];
                for(int j=base+off;j<base+off+half;j++){
                    double a=z[j],b=z[j+h];
                    z[j]=c*a+s*b;z[j+h]=c*b-s*a;
                }
            }
        }
    }
    for(int j=0;j<D;j++)if(__builtin_parity(k&j))z[j]=-z[j];
}
extern "C" void compile_map(int m,double gamma,double eta,const double *xi,double *Z,double* dots){
    int D=1<<m;double cs[]={cos(gamma),cos(gamma+eta)},sn[]={sin(gamma),sin(gamma+eta)};
    for(int k=0;k<D;k++)make_row(m,k,xi,cs,sn,Z+(size_t)k*D);
    for(int k=1;k<D;k++){
        const double* x=Z+(size_t)k*D;
        for(int i=__builtin_ctz(k)+1;i<m;i++){
            int l=(k>>(i+1)<<(i+1))+(1<<i);
            const double* y=Z+(size_t)l*D;
            double z=0.;
            #pragma omp simd reduction(+:z)
            for(int j=0;j<D;j++)z+=x[j]*y[j];
            dots[(size_t)k*m+i]=z;
        }
    }
}
struct Tree{
    int m;const double *G,*C,*S,*w;double* y;
    double path[32][32];
    void walk(int i,int base,double E){
        if(i<0){y[base]=E;return;}
        int k=base+(1<<i);auto row=G+(size_t)k*m;
        double x=0.,v=w[k];
        for(int j=i+1;j<m;j++)x+=row[j]*path[i+1][j];
        double c=C[k],s=S[k],z=2.*c*s*v*x;
        for(int j=i+1;j<m;j++)path[i][j]=c*path[i+1][j];
        path[i][i]=-s*v;
        walk(i-1,base,c*c*E+s*s*v*v-z);
        for(int j=i+1;j<m;j++)path[i][j]=s*path[i+1][j];
        path[i][i]=c*v;
        walk(i-1,k,s*s*E+c*c*v*v+z);
    }
};
extern "C" void moments(int m,int N,const double *dots,const double *C,const double *S,const double* w,double* y){
    int D=1<<m;
    for(int i=0;i<N;i++){
        Tree t{m,dots,C,S,w,y};t.walk(m-1,0,0.);
        C+=D;S+=D;w+=D;y+=D;
    }
}
extern "C" void onerow(int m,int k,double gamma,double eta,const double* xi,double* z){
    double cs[]={cos(gamma),cos(gamma+eta)},sn[]={sin(gamma),sin(gamma+eta)};
    make_row(m,k,xi,cs,sn,z);
}
