/* CPU power meter: prints watts now and total energy since it started.
 * Build: gcc -O2 -Wall -Wextra -o power power.c
 * Needs: sudo chmod o+r /sys/class/powercap/intel-rapl:0/energy_uj  (until reboot)
 */
#include <assert.h>
#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <string.h>
#include <time.h>

#define RAPL "/sys/class/powercap/intel-rapl:0/"
#define UJ_PER_KWH 3.6e12

/* The counter goes back to 0 after max, so new can be smaller than old. */
static uint64_t energy_used(uint64_t old, uint64_t new, uint64_t max)
{
    if (new >= old)
        return new - old;
    return (max - old) + new;
}

/* Returns 0 if it worked, -1 if not. */
static int read_u64(const char *path, uint64_t *out)
{
    FILE *f = fopen(path, "r");
    if (!f) {
        fprintf(stderr, "CPU: no access to %s: %s\n", path, strerror(errno));
        return -1;
    }
    int ok = fscanf(f, "%" SCNu64, out) == 1;
    fclose(f);
    if (!ok)
        fprintf(stderr, "CPU: no number in %s\n", path);
    return ok ? 0 : -1;
}

static double now_seconds(void)
{
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec + t.tv_nsec / 1e9;
}

int main(void)
{
    assert(energy_used(100, 250, 1000) == 150);
    assert(energy_used(900, 50, 1000) == 150); /* went back to 0 */

    uint64_t max, old, new, total = 0;
    if (read_u64(RAPL "max_energy_range_uj", &max) || read_u64(RAPL "energy_uj", &old))
        return 1;
    double t_old = now_seconds();

    for (;;) {
        nanosleep(&(struct timespec){ .tv_sec = 1 }, NULL);
        if (read_u64(RAPL "energy_uj", &new))
            return 1;
        double t_new = now_seconds();

        uint64_t used = energy_used(old, new, max);
        total += used;
        printf("\rCPU %6.1f W   total %.6f kWh ", used / 1e6 / (t_new - t_old), total / UJ_PER_KWH);
        fflush(stdout);

        old = new;
        t_old = t_new;
    }
}
