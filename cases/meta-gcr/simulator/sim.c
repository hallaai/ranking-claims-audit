// Reranking simulator with a known truth. Every policy is judged by the true value of the slate it builds.
// P(positive | slot) = sigmoid(b_i + g * sum over earlier j of S(topic_j, topic_i));  S = r*(-1 if same topic) + sqrt(1-r^2)*W[tj][ti]
// W is a fixed random table of topic-pair effects (sd 1), so r is the share of context that a plain repeat counter can express.
// After each slot the user leaves with probability q*(1-p). Models that need W see W + noise from n observations of each pair.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
#define N 40
#define T 12
#define KM 24
static uint64_t s=88172645463325252ULL; static double U(){s^=s<<13;s^=s>>7;s^=s<<17;return (s>>11)*(1.0/9007199254740992.0);}
static double Z(){return sqrt(-2*log(U()+1e-300))*cos(6.283185307179586*U());}
static double sg(double x){return 1/(1+exp(-x));}
static double b[N],Tr[T][T],Mh[T][T],q; static int t[N],K;
static double value(const int*a,int n,double M[T][T]){double v=0,sv=1;for(int k=0;k<n;k++){double x=b[a[k]];for(int j=0;j<k;j++)x+=M[t[a[j]]][t[a[k]]];double p=sg(x);v+=sv*p;sv*=1-q*(1-p);}return v;}
static void greedy(int*a,double M[T][T]){char u[N]={0};double c[N]={0};for(int k=0;k<K;k++){int m=-1;double y=-1e9;for(int i=0;i<N;i++)if(!u[i]&&b[i]+c[i]>y){y=b[i]+c[i];m=i;}a[k]=m;u[m]=1;for(int i=0;i<N;i++)c[i]+=M[t[m]][t[i]];}}
typedef struct{int a[KM];char u[N];double v,sv;}St;
static int cmp(const void*x,const void*y){double d=((double*)y)[0]-((double*)x)[0];return d>0?1:d<0?-1:0;}
static void beam(int*out,double M[T][T],int B){static St A[64],C[64];static double e[64*N][3];int n=1;memset(&A[0],0,sizeof(St));A[0].sv=1;
 for(int k=0;k<K;k++){int m=0;for(int z=0;z<n;z++)for(int i=0;i<N;i++)if(!A[z].u[i]){double x=b[i];for(int j=0;j<k;j++)x+=M[t[A[z].a[j]]][t[i]];double p=sg(x);e[m][0]=A[z].v+A[z].sv*p;e[m][1]=z;e[m][2]=i;m++;}
  qsort(e,m,sizeof(e[0]),cmp);n=m<B?m:B;for(int w=0;w<n;w++){int z=e[w][1],i=e[w][2];C[w]=A[z];double p=(e[w][0]-A[z].v)/A[z].sv;C[w].v=e[w][0];C[w].sv=A[z].sv*(1-q*(1-p));C[w].a[k]=i;C[w].u[i]=1;}memcpy(A,C,n*sizeof(St));}
 memcpy(out,A[0].a,sizeof(int)*K);}
static void local(int*a,double M[T][T]){double v=value(a,K,M);int go=1;while(go){go=0;for(int k=0;k<K;k++){for(int j=k+1;j<K;j++){int x=a[k];a[k]=a[j];a[j]=x;double w=value(a,K,M);if(w>v+1e-9){v=w;go=1;}else{x=a[k];a[k]=a[j];a[j]=x;}}
  for(int i=0;i<N;i++){int in=0;for(int j=0;j<K;j++)in|=a[j]==i;if(in)continue;int x=a[k];a[k]=i;double w=value(a,K,M);if(w>v+1e-9){v=w;go=1;}else a[k]=x;}}}}
int main(int c,char**v){ // g r spread K q nobs reps seed
 double g=atof(v[1]),r=atof(v[2]),sp=atof(v[3]);K=atoi(v[4]);q=atof(v[5]);double nobs=atof(v[6]);int R=atoi(v[7]);s^=(uint64_t)atoi(v[8])*0x9E3779B97F4A7C15ULL;for(int i=0;i<20;i++)U();
 enum{L=13};double lam[L]={0,.25,.5,.75,1,1.5,2,3,4,6,8,12,16};double S[5+L]={0},Q[5+L]={0},dgp[L]={0},dgp2[L]={0};double se=nobs>0?1/sqrt(nobs*.25):0;
 for(int z=0;z<R;z++){for(int i=0;i<T;i++)for(int j=0;j<T;j++){Tr[i][j]=g*(r*(i==j?-1:0)+sqrt(1-r*r)*Z());Mh[i][j]=Tr[i][j]+se*Z();}
  double mt[T];for(int i=0;i<T;i++)mt[i]=Z();   // users prefer some topics, so good candidates cluster
  for(int i=0;i<N;i++){t[i]=U()*T;b[i]=-.1+sp*(.7*mt[t[i]]+.714*Z());}
  int a[KM];double x[5+L];greedy(a,Mh);x[1]=value(a,K,Tr);beam(a,Mh,10);x[2]=value(a,K,Tr);local(a,Tr);x[3]=value(a,K,Tr);greedy(a,Tr);x[4]=value(a,K,Tr);x[0]=0;
  for(int l=0;l<L;l++){double P[T][T]={{0}};for(int i=0;i<T;i++)P[i][i]=-lam[l]*(g*r>.02?g*r:.02);greedy(a,P);x[5+l]=value(a,K,Tr);}
  for(int k=0;k<5+L;k++){S[k]+=x[k];Q[k]+=x[k]*x[k];}for(int l=0;l<L;l++){double d=x[1]-x[5+l];dgp[l]+=d;dgp2[l]+=d*d;}}
 int m=0;for(int l=0;l<L;l++)if(S[5+l]>S[5+m])m=l;double P=S[5]/R;double d=dgp[m]/R,sd=sqrt((dgp2[m]/R-d*d)/R);
 printf("%g,%g,%g,%d,%g,%g,%.5f,%.3f,%.3f,%.3f,%.3f,%.3f,%.3f,%g\n",g,r,sp,K,q,nobs,P,100*(S[5+m]/R/P-1),100*(S[1]/R/P-1),100*(S[2]/R/P-1),100*(S[4]/R/P-1),100*(S[3]/R/P-1),100*sd/P,lam[m]);}
