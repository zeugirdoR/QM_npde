#include <cmath>
#include <vector>
#include <algorithm>
extern "C" void exchange(int D,int E,int L,const double* r,const double* b,const double* U,const double* angle,int pin,double* q) {
    double h=0.;
    for(int i=0;i<D;i++)h+=r[i]*b[i];
    std::vector<double> v(D),w(D,0.);
    for(int i=0;i<D;i++)v[i]=b[i]-h*r[i];
    for(int k=0;k<L;k++)for(int e=0;e<E;e++){
        double a=0.,z=0.;
        auto u=U+e*D;
        for(int i=0;i<D;i++){a+=u[i]*v[i];z+=u[i]*w[i];}
        const double c=std::cos(angle[e])-1.,s=std::sin(angle[e]);
        const double dv=c*a-s*z,dw=s*a+c*z;
        for(int i=0;i<D;i++){v[i]+=dv*u[i];w[i]+=dw*u[i];}
    }
    double d=0.;
    for(int i=0;i<D;i++)d+=v[i]*v[i];
    for(int i=0;i<D;i++)q[i]=(h*h+d)*r[i]*r[i]+w[i]*w[i]+(pin?0.:2.*h*r[i]*w[i]);
}
