// Optional one-thread native kernel. Each sweep holds the target fixed and
// exactly solves each proper-orthogonal two-qubit Procrustes subproblem.
#include <Eigen/Dense>
#include <cmath>
#include <vector>
#include <cstring>
using Mat=Eigen::Matrix<double,4,4,Eigen::RowMajor>;
using V=Eigen::Vector4d;
using Map=Eigen::Map<Mat>;
inline V load(const double *p,int h) {
    return V(p[0],p[1],p[h],p[h+1]);
}
inline void save(double *p,int h,const V& v) {
    p[0]=v[0];p[1]=v[1];p[h]=v[2];p[h+1]=v[3];
}
void apply(double* v,int M,int j,const Mat& A) {
    int h=2<<j;
    for(int i=0;i<2*M;i+=2*h)for(int k=i;k<i+h;k+=2)
        save(v+k,h,A*load(v+k,h));
}
extern "C" void update_gates(int m,int count,double* gates,double* v,double* target) {
    const int M=1<<m;
    for(int i=count-1;i>=0;--i) {
        int u=i%(2*m-2), j=std::min(u,2*m-2-u),h=2<<j;
        Map G(gates+16*i);
        Mat S=Mat::Zero();
        for(int l=0;l<2*M;l+=2*h)for(int k=l;k<l+h;k+=2) {
            V b=G.transpose()*load(v+k,h);
            S.noalias()+=load(target+k,h)*b.transpose();
            save(v+k,h,b);
        }
        Mat W;
        {
            S+=1.e-10*G;
            Eigen::JacobiSVD<Mat> svd(S,Eigen::ComputeFullU|Eigen::ComputeFullV);
            Mat U=svd.matrixU(), VT=svd.matrixV().transpose();
            if((U*VT).determinant()<0.)U.col(3)*=-1.;
            W=U*VT;
        }
        G=W;
        apply(target,M,j,W.transpose());
    }
    std::fill(v,v+2*M,0.);
    for(int l=0;l<M;l++)v[2*l]=1./std::sqrt(M);
    for(int i=0;i<count;i++){ int u=i%(2*m-2); apply(v,M,std::min(u,2*m-2-u),Map(gates+16*i)); }
}
