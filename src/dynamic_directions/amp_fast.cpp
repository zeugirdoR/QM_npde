// Real parity rotations on the logical registers only. Site 0 is the LSB.
#include <cmath>
#include <algorithm>
#include <vector>
extern "C" void pulse(int n,int r,int E,const double* start,const int* ij,
                         const double* a,const double* b,double* probs) {
    int D=1<<n;
    std::vector<double> tmp(D);
    for(int rep=0;rep<r;++rep) {
        double* v=tmp.data();
        std::copy(start,start+D,v);
        for(int e=0;e<E;++e) {
            const int i=1<<ij[2*e],j=1<<ij[2*e+1];
            const double ca=std::cos(a[rep*E+e]),sa=std::sin(a[rep*E+e]);
            const double cb=std::cos(b[rep*E+e]),sb=std::sin(b[rep*E+e]);
            for(int h=0;h<D;h+=2*j)for(int u=h;u<h+j;u+=2*i){
                for(int k=u;k<u+i;++k){
                    double w=v[k],z=v[k+i+j],x=v[k+j],y=v[k+i];
                    v[k]=ca*w-sa*z;v[k+i+j]=sa*w+ca*z;
                    v[k+j]=cb*x-sb*y;v[k+i]=sb*x+cb*y;
                }
            }
        }
        // Logical X measurement via an orthonormal Walsh transform.
        for(int t=1;t<D;t*=2)for(int l=0;l<D;l+=2*t)for(int i=l;i<l+t;++i) {
            const double h=v[i]; v[i]+=v[i+t];v[i+t]=h-v[i+t];
        }
        for(int i=0;i<D;++i)v[i]=v[i]*v[i]/D;
        std::copy(v,v+D,probs+rep*D);
    }
}
