// Exposure bias in slate generation. A pairwise context model is FITTED on slates built by a logging policy, then builds its own slates.
// Truth: P(positive|slot) = sigmoid(b_i + sum_{earlier j} W[tj][ti] - h*max(0, same-topic count - 1)).  W ~ g*N(0,1), minus rep on the diagonal.
// The fitted model knows b exactly, has the pairwise form, and never has the h term. h=0 -> correctly specified.
#include <stdio.h>
#include <stdlib.h>
#include <math.h>
#include <string.h>
#include <stdint.h>
#define N 40
#define T 12
#define KM 24
static uint64_t s=88172645463325252ULL;static double U(){s^=s<<13;s^=s>>7;s^=s<<17;return (s>>11)*(1.0/9007199254740992.0);}
static double Z(){return sqrt(-2*log(U()+1e-300))*cos(6.283185307179586*U());}static double sg(double x){return 1/(1+exp(-x));}
static double b[N],W[T][T],h;static int t[N],K;typedef double Mt[T][T];
static void pool(){double m[T];for(int i=0;i<T;i++)m[i]=Z();for(int i=0;i<N;i++){t[i]=U()*T;b[i]=-.1+.7*(.7*m[t[i]]+.714*Z());}}
static double tru(const int*a,int k){double x=b[a[k]];int c=0;for(int j=0;j<k;j++){x+=W[t[a[j]]][t[a[k]]];c+=t[a[j]]==t[a[k]];}return sg(x-h*(c>1?c-1:0));}
static double mod(const int*a,int k,Mt M){double x=b[a[k]];for(int j=0;j<k;j++)x+=M[t[a[j]]][t[a[k]]];return sg(x);}
static void greedy(int*a,Mt M){char u[N]={0};double c[N]={0};for(int k=0;k<K;k++){int m=-1;double y=-1e9;for(int i=0;i<N;i++)if(!u[i]&&b[i]+c[i]>y){y=b[i]+c[i];m=i;}a[k]=m;u[m]=1;for(int i=0;i<N;i++)c[i]+=M[t[m]][t[i]];}}
static void logp(int*a,int P){ // 0 uniform random slates; 1 best b with noise; 2 same, but at most one item per topic while topics remain
 char u[N]={0};int c[T]={0};double q[N];for(int i=0;i<N;i++)q[i]=P==0?U():b[i]+.3*Z();for(int k=0;k<K;k++){int m=-1;double y=-1e9;for(int i=0;i<N;i++)if(!u[i]){double x=q[i]-(P==2?100*c[t[i]]:0);if(x>y){y=x;m=i;}}a[k]=m;u[m]=1;c[t[m]]++;}}
typedef struct{signed char t[KM];float b[KM];char y[KM];}Lg;
static int IT=60;static double L2=4;
// Ridge logistic regression, full batch. The penalty L2/2*w^2 acts on every pair, seen or not (L2=1/prior variance). Jacobi-preconditioned steps.
static void fit(Lg*D,int L,Mt M,double unused){memset(M,0,sizeof(Mt));for(int e=0;e<IT;e++){double G[T][T]={{0}},H[T][T]={{0}};
 for(int z=0;z<L;z++){Lg*d=D+z;for(int k=1;k<K;k++){double x=d->b[k];for(int j=0;j<k;j++)x+=M[d->t[j]][d->t[k]];double p=sg(x),g=p-d->y[k],q=p*(1-p)*k;for(int j=0;j<k;j++){G[d->t[j]][d->t[k]]+=g;H[d->t[j]][d->t[k]]+=q;}}}
 for(int i=0;i<T;i++)for(int j=0;j<T;j++)M[i][j]-=(G[i][j]+L2*M[i][j])/(H[i][j]+L2);}}
int main(int c,char**v){ // g rep h K logger L mix reps seed
 double g=atof(v[1]),rep=atof(v[2]);h=atof(v[3]);K=atoi(v[4]);int P=atoi(v[5]),L=atoi(v[6]);double mix=atof(v[7]);int R=atoi(v[8]);s^=(uint64_t)atoi(v[9])*0x9E3779B97F4A7C15ULL;for(int i=0;i<20;i++)U();
 if(getenv("IT"))IT=atoi(getenv("IT"));if(getenv("L2"))L2=atof(getenv("L2"));Lg*D=malloc(sizeof(Lg)*2L*L);enum{Q=400};double A[12]={0},V2=0,V3=0,F=0,FL=0;
 for(int r=0;r<R;r++){for(int i=0;i<T;i++)for(int j=0;j<T;j++)W[i][j]=g*Z()-(i==j?rep:0);
  Mt M,M2,Zr;memset(Zr,0,sizeof(Zr));int a[KM];
  for(int z=0;z<L;z++){pool();logp(a,U()<mix?0:P);for(int k=0;k<K;k++){D[z].t[k]=t[a[k]];D[z].b[k]=b[a[k]];D[z].y[k]=U()<tru(a,k);}}
  fit(D,L,M,1);
  for(int z=L;z<2*L;z++){pool();greedy(a,M);for(int k=0;k<K;k++){D[z].t[k]=t[a[k]];D[z].b[k]=b[a[k]];D[z].y[k]=U()<tru(a,k);}}   // one more round: the model's own slates are logged and added
  fit(D,2*L,M2,1);double w[12]={0};
  for(int z=0;z<Q;z++){pool();
   logp(a,P);for(int k=0;k<K;k++){w[0]+=mod(a,k,M);w[1]+=tru(a,k);}        // promised / real on the logging policy's slates
   greedy(a,M);for(int k=0;k<K;k++){double m=mod(a,k,M),x=tru(a,k);w[2]+=m;w[3]+=x;if(k==K-1){w[8]+=m;w[9]+=x;}}
   greedy(a,Zr);for(int k=0;k<K;k++)w[4]+=tru(a,k);
   greedy(a,W);for(int k=0;k<K;k++)w[5]+=tru(a,k);
   greedy(a,M2);for(int k=0;k<K;k++){w[6]+=mod(a,k,M2);w[7]+=tru(a,k);}}
  for(int i=0;i<12;i++)A[i]+=w[i]/Q/R;double d=100*(w[3]/w[4]-1);V2+=d/R;V3+=d*d/R;d=100*(w[2]/w[3]-1);F+=d/R;FL+=d*d/R;}
 // over-promise on logged slates %, on own slates %, last slot %, real gain over pointwise %, oracle-greedy gain %, gain and over-promise after one round on own slates, se
 printf("%g,%g,%g,%d,%d,%d,%g,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f,%.2f\n",g,rep,h,K,P,L,mix,100*(A[0]/A[1]-1),F,100*(A[8]/A[9]-1),V2,100*(A[5]/A[4]-1),100*(A[7]/A[4]-1),100*(A[6]/A[7]-1),sqrt((V3-V2*V2)/R),sqrt((FL-F*F)/R));}
