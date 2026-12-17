#include <omp.h>

#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#define Max(a,b) ((a)>(b)?(a):(b))

#ifndef N
#define N (2*2*2*2*2*2+2)
#endif
#ifndef ITMAX
#define ITMAX 100
#endif

const int itmax = ITMAX;
double maxeps = 1e-8, eps;
double A[N][N], F[N][N];

void init(void);
void relax(void);
void verify(void);

int main(void)
{
    int it;
    init();

    double start = omp_get_wtime();

    for (it = 1; it <= itmax; it++) {
        eps = 0.;
        relax();
    
        printf("it=%4i eps=%.12e\n", it, eps);
        if (eps < maxeps) break;
    }
    double end = omp_get_wtime();

    printf("\ntime=%.12e\n", end - start);

    verify();
    return 0;
}

void init(void)
{
    for (int i = N - 1; i >= 0; i--)
    for (int j = N - 1; j >= 0; j--) {
        double x = (double)i / (N - 1), y = (double)j / (N - 1);
        F[i][j] = 0.4 + 0.2 * sin(4.0 * x) * cos(2.0 * y);
        if (i == 0 || j == 0 || i == N - 1 || j == N - 1)
            A[i][j] = 0.2 + 0.25 * exp(-x) + 0.1 * sin(3.0 * y + x);
        else
            A[i][j] = 0.2 * A[i+1][j] + 0.1 * A[i][j+1]
                    + 0.7 * (1.0 + cos(x + 2.0 * y));
    }
}

void relax(void)
{
    #pragma omp parallel 
    {

    
    for (int s = 2*N - 4; s >= N-1; s--) {

        #pragma omp task in_reduction(max: eps) 
        for (int j = N - 2; j >= s - N + 2; j--) {
            int i = s - j;
            double e = A[i][j];
            A[i][j] = (1.6 * A[i-1][j] + 0.8 * A[i+1][j]
                    + 1.1 * A[i][j-1] + 2.2 * A[i][j+1]
                    + 0.15 * F[i][j]) / 5.85;
            eps = Max(eps, fabs(e - A[i][j]));
        }
        
    }

    for (int s = N - 2; s >= 1; s--) {

        #pragma omp task in_reduction(max: eps) 
        for (int i = 1; i <= s - 1; i++) {
            int j = s - i;
            double e = A[i][j];
            A[i][j] = (1.6 * A[i-1][j] + 0.8 * A[i+1][j]
                    + 1.1 * A[i][j-1] + 2.2 * A[i][j+1]
                    + 0.15 * F[i][j]) / 5.85;
            eps = Max(eps, fabs(e - A[i][j]));
        }
    }

    }
    

}

void verify(void)
{
    double s = 0.;
    for (int i = 0; i < N; i++)
    for (int j = 0; j < N; j++)
        s += A[i][j] * (i + 1.0) * (j + 1.0) / ((double)N * N);
    printf("S=%.12e\n", s);
}
