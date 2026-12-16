/* Leapfrog wave equation on a ring, one row, with an optionally coarse stretch.
   policy: 0 fine, 1 lazy (always coarse), 2 adaptive (coarse while the
   stretch and its buffers are quiet), 3 incoming (refine only when a wave
   above theta is arriving in the buffers; go coarse again once everything,
   stretch included, is quiet).
   Mirrors simdetect.worlds.simulate for a single row. */
#include <math.h>
#include <stdlib.h>
#include <string.h>

static void project(double *u, int lo, int hi, int c) {
    for (int k0 = lo; k0 + c <= hi - 1; k0 += c) {
        double a = u[k0], b = u[k0 + c];
        for (int j = 1; j < c; j++) u[k0 + j] = a + (b - a) * j / (double)c;
    }
}

void ring_sim(double *u_prev, double *u, int n, int steps, double dt,
              int lo, int hi, int c, int policy, double theta, int buffer,
              double edge_scale, double a1, double a2, const int *dets, int ndet,
              double *traces, double *coarse_frac,
              const signed char *sched_in, signed char *sched_out) {
    double *un = malloc(sizeof(double) * n);
    double dt2 = dt * dt;
    int was = 0, ncoarse = 0;
    int lob = lo - buffer, hib = hi + buffer;
    for (int t = 0; t < steps; t++) {
        int coarse = 0;
        if (c > 1 && policy == 1) coarse = 1;
        else if (c > 1 && policy == 2) {
            double m = 0;
            for (int j = lob; j < hib; j++) { double a = fabs(u[((j % n) + n) % n]); if (a > m) m = a; }
            coarse = (m <= theta);
        } else if (c > 1 && policy == 3) {
            double mb = 0, mr = 0;
            for (int j = lob; j < lo; j++) { double a = fabs(u[((j % n) + n) % n]); if (a > mb) mb = a; }
            for (int j = hi; j < hib; j++) { double a = fabs(u[((j % n) + n) % n]); if (a > mb) mb = a; }
            for (int j = lo; j < hi; j++) { double a = fabs(u[j]); if (a > mr) mr = a; }
            if (was) coarse = (mb <= theta);
            else coarse = (mb <= theta && mr <= theta);
        } else if (c > 1 && policy == 4) {
            coarse = sched_in[t] != 0;
        }
        if (sched_out) sched_out[t] = (signed char)coarse;
        if (coarse && !was) { project(u, lo, hi, c); project(u_prev, lo, hi, c); }
        for (int j = 0; j < n; j++) {
            int jl = j == 0 ? n - 1 : j - 1, jr = j == n - 1 ? 0 : j + 1;
            double lap = u[jl] + u[jr] - 2 * u[j];
            un[j] = 2 * u[j] - u_prev[j] + dt2 * lap;
        }
        if (coarse) {
            for (int j = lo + c; j <= hi - 1 - c; j += c) {
                double lap = a1 * (u[j - c] + u[j + c] - 2 * u[j]);
                if (a2 != 0.0) lap += a2 * (u[j - 2 * c] + u[j + 2 * c] - 2 * u[j]);
                un[j] = 2 * u[j] - u_prev[j] + dt2 * lap;
            }
            if (edge_scale != 1.0) {
                int e[2] = {lo, hi - 1};
                for (int q = 0; q < 2; q++) {
                    int j = e[q];
                    double lap = (u[j - 1] + u[j + 1] - 2 * u[j]) * edge_scale;
                    un[j] = 2 * u[j] - u_prev[j] + dt2 * lap;
                }
            }
            project(un, lo, hi, c);
        }
        memcpy(u_prev, u, sizeof(double) * n);
        memcpy(u, un, sizeof(double) * n);
        ncoarse += coarse;
        was = coarse;
        for (int d = 0; d < ndet; d++) traces[(size_t)d * steps + t] = u[dets[d]];
    }
    *coarse_frac = (double)ncoarse / steps;
    free(un);
}
