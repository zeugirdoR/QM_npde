// Real parity rotations on the logical registers only. Site 0 is the LSB.
#include <cmath>
#include <algorithm>
#include <vector>
extern "C" void propagate(int n,int r,int E,const double* start,const int* ij,
                         const double* a,const double* b,double* xz,double* state) {
    int D=1<<n;
    std::vector<double> tmp(D);
    for(int rep=0;rep<r;++rep) {
        double* v=tmp.data();
        std::copy(start,start+D,v);
        for(int e=0;e<E;++e) {
            const int i=1<<ij[2*e],j=1<<ij[2*e+1];
            const double ca=std::cos(a[rep]),sa=std::sin(a[rep]);
            const double cb=std::cos(b[rep]),sb=std::sin(b[rep]);
            for(int h=0;h<D;h+=2*j)for(int u=h;u<h+j;u+=2*i){
                for(int k=u;k<u+i;++k){
                    double w=v[k],z=v[k+i+j],x=v[k+j],y=v[k+i];
                    v[k]=ca*w-sa*z;v[k+i+j]=sa*w+ca*z;
                    v[k+j]=cb*x-sb*y;v[k+i]=sb*x+cb*y;
                }
            }
        }
        double x=0.,z=0.;
        for(int k=0;k<D;k+=2){x+=2*v[k]*v[k+1];z+=v[k]*v[k]-v[k+1]*v[k+1];}
        xz[2*rep]=x;xz[2*rep+1]=z;
    }
    std::copy(tmp.begin(),tmp.end(),state);
}
