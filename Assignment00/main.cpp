// Independent adaptation of examples 1–19 in Arykov, Gorodnichev,
// Schukin, Parallel programming with shared memory. OpenMP (2019).
#include <omp.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <iomanip>
#include <iostream>
#include <numeric>
#include <queue>
#include <random>
#include <vector>
using namespace std;

void ex1() {
    int id=1234; const char* message="Hello from thread";
    cout << "Initial id=" << id << '\n';
    #pragma omp parallel private(id) shared(message)
    {
        id=omp_get_thread_num();
        #pragma omp critical(output)
        cout << message << ' ' << id << ", team=" << omp_get_num_threads() << '\n';
    }
    cout << "Original id=" << id << '\n';
}
void ex2() {
    int sum=0; vector<int> a(100); iota(a.begin(),a.end(),0);
    #pragma omp parallel reduction(+:sum)
    {
        int id=omp_get_thread_num(), nt=omp_get_num_threads();
        int q=100/nt,r=100%nt, start=id*q+min(id,r), end=start+q+(id<r);
        for(int i=start;i<end;++i) sum+=a[i];
        #pragma omp critical(output)
        cout << "thread=" << id << " partial=" << sum << '\n';
    }
    cout << "Final sum=" << sum << " expected=4950\n";
}
void ex3() {
    omp_set_num_threads(4);
    #pragma omp parallel num_threads(2)
    {
        #pragma omp single
        cout << "Explicit team=" << omp_get_num_threads() << '\n';
    }
    const int n=1000000; int hits=0;
    #pragma omp parallel reduction(+:hits)
    {
        mt19937 gen(2026+omp_get_thread_num()); uniform_real_distribution<double> d(-1,1);
        #pragma omp single
        cout << "Default team=" << omp_get_num_threads() << '\n';
        #pragma omp for
        for(int i=0;i<n;++i){double x=d(gen),y=d(gen); hits+=(x*x+y*y<=1);}
    }
    cout << "Pi estimate=" << 4.0*hits/n << '\n';
}
void ex4() {
    #pragma omp parallel num_threads(8)
    {
        int id=omp_get_thread_num(), nt=omp_get_num_threads();
        for(int i=0;i<nt;++i){
            if(id==i) cout << "Ordered thread " << id << '/' << nt << '\n';
            #pragma omp barrier
        }
    }
}
void ex5(){
    int sum=0;
    #pragma omp parallel reduction(+:sum)
    {
        #pragma omp for
        for(int i=0;i<100;++i) sum+=i;
        #pragma omp critical(output)
        cout << "thread=" << omp_get_thread_num() << " partial=" << sum << '\n';
    }
    cout << "Separate parallel/for sum=" << sum << '\n';
    sum=0;
    #pragma omp parallel for reduction(+:sum)
    for(int i=0;i<100;++i) sum+=i;
    cout << "Combined parallel for sum=" << sum << '\n';
}
void ex6(){
    int count=0;
    #pragma omp parallel num_threads(4)
    {
        #pragma omp sections firstprivate(count)
        {
            #pragma omp section
            { ++count;
              #pragma omp critical(output)
              cout << "section A: thread=" << omp_get_thread_num() << " count=" << count << '\n'; }
            #pragma omp section
            { ++count;
              #pragma omp critical(output)
              cout << "section B: thread=" << omp_get_thread_num() << " count=" << count << '\n'; }
        }
    }
    cout << "Original count=" << count << '\n';
}
double task_sum(const double* a,int n){
    if(n==0) return 0;
    if(n==1) return *a;
    double x=0,y=0; int k=n/2;
    #pragma omp task shared(x) firstprivate(a,k)
    x=task_sum(a,k);
    #pragma omp task shared(y) firstprivate(a,k,n)
    y=task_sum(a+k,n-k);
    #pragma omp taskwait
    return x+y;
}
void ex7(){
    vector<double> a(1000); iota(a.begin(),a.end(),0.0); double sum=0;
    #pragma omp parallel
    {
        #pragma omp single
        sum=task_sum(a.data(),static_cast<int>(a.size()));
    }
    cout << "Task sum=" << sum << " expected=499500\n";
}
// Deliberate data race, as in the textbook. Not production code.
void ex8(){
    int var=123;
    #pragma omp parallel shared(var)
    {
        #pragma omp task shared(var)
        {
            #pragma omp critical(output)
            cout << "Task read var=" << var << '\n';
        }
        var=321;
    }
}
// Deliberately unsafe interaction of tasks and unnamed critical regions.
void ex9(){
    #pragma omp parallel
    {
        #pragma omp task
        {
            #pragma omp critical
            cerr << "Task 1 entered critical\n";
        }
        #pragma omp critical
        {
            cerr << "Outer critical\n";
            #pragma omp task
            cerr << "Task 2\n";
        }
    }
    cout << "Completed (deadlock did not manifest in this run)\n";
}
void ex10(){
    float a[80],b[80],sum=0; for(int i=0;i<80;++i) a[i]=b[i]=i;
    #pragma omp simd collapse(2) reduction(+:sum)
    for(int i=0;i<40;++i) for(int j=0;j<2;++j) sum+=a[i*2+j]+b[i*2+j];
    cout << "SIMD sum=" << sum << " expected=6320\n";
}
#pragma omp declare simd uniform(fact)
double add1(double a,double b,double fact){return a+b+fact;}
#pragma omp declare simd uniform(a,b,fact) linear(i:1)
double add2(double* a,double* b,int i,double fact){return a[i]+b[i]+fact;}
#pragma omp declare simd uniform(fact) linear(a,b:1)
double add3(double* a,double* b,double fact){return *a+*b+fact;}
void ex11(){
    constexpr int n=32; double a[n],b[n];
    for(int i=0;i<n;++i){a[i]=i;b[i]=n-i;}
    #pragma omp simd
    for(int i=0;i<n;++i){double tmp=add1(a[i],b[i],1);a[i]=add2(a,b,i,1)+tmp;a[i]=add3(&a[i],&b[i],1);}
    for(int i=0;i<n;++i) cout << i << ' ' << a[i] << " expected=" << 99-i << '\n';
}
void sum_race(bool fixed){
    const int n=100000; vector<int> a(n); iota(a.begin(),a.end(),0);
    long long sum=0; // 64-bit avoids unrelated integer overflow.
    if(fixed){
        #pragma omp parallel for
        for(int i=0;i<n;++i){
            #pragma omp critical
            sum+=a[i];
        }
    }else{
        // Intentional race on sum.
        #pragma omp parallel for
        for(int i=0;i<n;++i) sum+=a[i];
    }
    cout << "Sum=" << sum << " expected=" << 1LL*n*(n-1)/2 << '\n';
}
void ex13(bool fixed){
    constexpr int n=100; queue<int> q; omp_lock_t queue_lock,io_lock;
    omp_init_lock(&queue_lock); omp_init_lock(&io_lock);
    #pragma omp parallel sections num_threads(2)
    {
        #pragma omp section
        {
            for(int i=0;i<n;++i){
                omp_set_lock(&queue_lock); omp_set_lock(&io_lock);
                q.push(i); if(i%20==0) cout << "Put " << i << endl;
                omp_unset_lock(&io_lock);omp_unset_lock(&queue_lock);
            }
        }
        #pragma omp section
        {
            bool working=true;
            while(working){
                if(fixed){omp_set_lock(&queue_lock);omp_set_lock(&io_lock);}
                else {omp_set_lock(&io_lock);omp_set_lock(&queue_lock);}
                if(!q.empty()){int v=q.front();q.pop();if(v%20==0) cout << "Get " << v << endl;working=v<n-1;}
                if(fixed){omp_unset_lock(&io_lock);omp_unset_lock(&queue_lock);}
                else {omp_unset_lock(&queue_lock);omp_unset_lock(&io_lock);}
            }
        }
    }
    omp_destroy_lock(&queue_lock); omp_destroy_lock(&io_lock);
    cout << "Completed\n";
}
// Same numerical problem for examples 15–18; preserve Dirichlet boundaries
// in both arrays (the textbook leaves A_next boundary entries uninitialized
// to their required values). Row-major storage; identical iteration limit.
void jacobi(int version,int n,int limit){
    const double h=1.0/(n-1),eps=1e-8;
    vector<double>a(size_t(n)*n),b(a.size()),f(a.size());
    auto init=[&](int i,int j){size_t k=size_t(i)*n+j;double x=i*h,y=j*h;
        if(i==0||j==0||i==n-1||j==n-1) a[k]=b[k]=sin(x)*cos(y);
        f[k]=-2*sin(x)*cos(y);};
    double t0=omp_get_wtime();
    if(version==15){for(int j=0;j<n;++j)for(int i=0;i<n;++i)init(i,j);}
    else if(version==16){for(int i=0;i<n;++i)for(int j=0;j<n;++j)init(i,j);}
    else{
        #pragma omp parallel for schedule(static)
        for(int i=0;i<n;++i)for(int j=0;j<n;++j)init(i,j);
    }
    double t1=omp_get_wtime(),norm=0; int iter=0;
    auto update=[&](int i,int j){size_t k=size_t(i)*n+j;b[k]=(a[k-n]+a[k+n]+a[k-1]+a[k+1]-h*h*f[k])/4;return fabs(b[k]-a[k]);};
    do{
        norm=0;
        if(version==15){
            #pragma omp parallel for reduction(max:norm) schedule(static)
            for(int j=1;j<n-1;++j)for(int i=1;i<n-1;++i)norm=max(norm,update(i,j));
        }else if(version==18){
            #pragma omp parallel for reduction(max:norm) schedule(dynamic,100)
            for(int i=1;i<n-1;++i)for(int j=1;j<n-1;++j)norm=max(norm,update(i,j));
        }else{
            #pragma omp parallel for reduction(max:norm) schedule(static)
            for(int i=1;i<n-1;++i)for(int j=1;j<n-1;++j)norm=max(norm,update(i,j));
        }
        if(version<=16)a=b;
        else if(version==18){
            #pragma omp parallel for schedule(dynamic,100)
            for(int i=0;i<n;++i)for(int j=0;j<n;++j)a[size_t(i)*n+j]=b[size_t(i)*n+j];
        }else{
            #pragma omp parallel for schedule(static)
            for(int i=0;i<n;++i)for(int j=0;j<n;++j)a[size_t(i)*n+j]=b[size_t(i)*n+j];
        }
        ++iter;
    }while(norm>eps&&iter<limit);
    double t2=omp_get_wtime();
    double error=0;
    for(int i=0;i<n;++i)for(int j=0;j<n;++j)error=max(error,abs(a[size_t(i)*n+j]-sin(i*h)*cos(j*h)));
    cout<<setprecision(10)<<"N="<<n<<" threads="<<omp_get_max_threads()<<" iterations="<<iter<<" norm="<<norm<<" max_error="<<error<<" converged="<<(norm<=eps?"yes":"no")<<" init_s="<<t1-t0<<" solve_s="<<t2-t1<<" total_s="<<t2-t0<<'\n';
}
void ex19(){int a[100],b[100];for(int i=0;i<100;++i)b[i]=i;
    #pragma omp parallel for
    for(int i=0;i<100;++i){a[i]=b[i];b[i]=2*a[i];}
    int sum=0;
    #pragma omp parallel for reduction(+:sum)
    for(int i=0;i<100;++i)sum+=a[i]+b[i];
    cout<<"Result="<<sum<<" expected=14850\n";
}
int main(int argc,char**argv){
    omp_set_dynamic(0);
    if(argc<2){cerr<<"Usage: ./lab0 0..19 [N iterations | fixed]\n";return 2;}
    int n=atoi(argv[1]);
    cout<<unitbuf;
    if(n==0){cout<<"_OPENMP="<<_OPENMP<<" processors="<<omp_get_num_procs()<<" default_max_threads="<<omp_get_max_threads()<<" thread_limit="<<omp_get_thread_limit()<<'\n';
        #pragma omp parallel
        {
            #pragma omp single
            cout<<"Actual default team="<<omp_get_num_threads()<<'\n';
        }
        return 0;}
    switch(n){case 1:ex1();break;case 2:ex2();break;case 3:ex3();break;case 4:ex4();break;case 5:ex5();break;case 6:ex6();break;case 7:ex7();break;case 8:ex8();break;case 9:ex9();break;case 10:ex10();break;case 11:ex11();break;case 12:sum_race(false);break;case 13:ex13(argc>2);break;case 14:sum_race(true);break;case 15:case 16:case 17:case 18:{int grid=argc>2?atoi(argv[2]):512,lim=argc>3?atoi(argv[3]):300;if(grid<3||grid>4096||lim<1)return 2;jacobi(n,grid,lim);break;}case 19:ex19();break;default:return 2;}
}
