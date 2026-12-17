/* 2D leapfrog wave equation on an n x n periodic grid (index [x*n + y]) with an
   optional low-detail slab: x in [lo, lo+L], all y. Inside the slab only points
   with (x-lo) % c == 0 and y % c == 0 are evolved; the rest are refilled by
   bilinear interpolation after every step.

   Kept points use, per axis:
     y axis: coarse operator  a1 (u[y-c] + u[y+c] - 2u) + a2 (u[y-2c] + u[y+2c] - 2u)
     x axis: the same coarse operator, except on the two faces (x = lo, lo+L),
             where the fine 3-point stencil is used, scaled by edge_scale
             (1 = linear edges, 2/(1+c) = patched).
   Runs `steps` steps in place on u_prev, u. If rec_down / rec_up are not NULL,
   column x_down / x_up (all y) is recorded after every step (steps x n). */
#include <stdlib.h>
#include <string.h>

#define IDX(x, y) ((size_t)(x) * n + (size_t)(y))

static int wrap(int a, int n) { a %= n; return a < 0 ? a + n : a; }

static void project(double *u, int n, int lo, int L, int c) {
    /* along y on kept columns, then along x on every row of the slab */
    for (int x = lo; x <= lo + L; x += c)
        for (int y0 = 0; y0 < n; y0 += c) {
            int y1 = wrap(y0 + c, n);
            double a = u[IDX(x, y0)], b = u[IDX(x, y1)];
            for (int j = 1; j < c; j++) u[IDX(x, y0 + j)] = a + (b - a) * j / (double)c;
        }
    for (int x0 = lo; x0 < lo + L; x0 += c)
        for (int y = 0; y < n; y++) {
            double a = u[IDX(x0, y)], b = u[IDX(x0 + c, y)];
            for (int j = 1; j < c; j++) u[IDX(x0 + j, y)] = a + (b - a) * j / (double)c;
        }
}

void plane_sim(double *u_prev, double *u, int n, int steps, double dt,
               int lo, int L, int c, double a1, double a2, double edge_scale, int lazy,
               int x_down, int x_up, double *rec_down, double *rec_up) {
    double *un = malloc(sizeof(double) * (size_t)n * n);
    double dt2 = dt * dt;
    if (lazy && c > 1) { project(u, n, lo, L, c); project(u_prev, n, lo, L, c); }
    for (int t = 0; t < steps; t++) {
        for (int x = 0; x < n; x++) {
            int xl = x == 0 ? n - 1 : x - 1, xr = x == n - 1 ? 0 : x + 1;
            for (int y = 0; y < n; y++) {
                int yl = y == 0 ? n - 1 : y - 1, yr = y == n - 1 ? 0 : y + 1;
                size_t i = IDX(x, y);
                double lap = u[IDX(xl, y)] + u[IDX(xr, y)] + u[IDX(x, yl)] + u[IDX(x, yr)] - 4 * u[i];
                un[i] = 2 * u[i] - u_prev[i] + dt2 * lap;
            }
        }
        if (lazy && c > 1) {
            for (int x = lo; x <= lo + L; x += c) {
                int face = (x == lo || x == lo + L);
                for (int y = 0; y < n; y += c) {
                    size_t i = IDX(x, y);
                    double ui = u[i];
                    double ly = a1 * (u[IDX(x, wrap(y - c, n))] + u[IDX(x, wrap(y + c, n))] - 2 * ui);
                    if (a2 != 0.0) ly += a2 * (u[IDX(x, wrap(y - 2 * c, n))] + u[IDX(x, wrap(y + 2 * c, n))] - 2 * ui);
                    double lx;
                    if (face) {
                        lx = edge_scale * (u[IDX(x - 1, y)] + u[IDX(x + 1, y)] - 2 * ui);
                    } else {
                        lx = a1 * (u[IDX(x - c, y)] + u[IDX(x + c, y)] - 2 * ui);
                        if (a2 != 0.0) lx += a2 * (u[IDX(x - 2 * c, y)] + u[IDX(x + 2 * c, y)] - 2 * ui);
                    }
                    un[i] = 2 * ui - u_prev[i] + dt2 * (lx + ly);
                }
            }
            project(un, n, lo, L, c);
        }
        memcpy(u_prev, u, sizeof(double) * (size_t)n * n);
        memcpy(u, un, sizeof(double) * (size_t)n * n);
        if (rec_down) memcpy(rec_down + (size_t)t * n, u + (size_t)x_down * n, sizeof(double) * n);
        if (rec_up) memcpy(rec_up + (size_t)t * n, u + (size_t)x_up * n, sizeof(double) * n);
    }
    free(un);
}
