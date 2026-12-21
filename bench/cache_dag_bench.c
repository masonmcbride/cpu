/*
 * Cache DAG experiment for macOS and Linux. Uses one thread and system C.
 *
 *   clang -O3 cache_dag_bench.c -o cache_dag_bench
 *   ./cache_dag_bench > cache_results.csv
 *
 * -O3 enables optimization and vectorization. -o names the executable.
 * The shell's > writes the CSV to a file, replacing previous contents.
 * Run on an otherwise idle machine. On macOS, user-initiated priority is
 * a scheduling hint. The OS still chooses the core and may move this thread.
 *
 * All offsets, strides and tile sizes count uint32_t values. The allocation
 * starts on a 16 KiB virtual boundary. Timings include loop overhead and
 * measure elapsed time. Cache misses and processor cycles are not measured.
 * The last field records the virtual base of the benchmark's own buffer.
 * It belongs to this run only. It is never dereferenced by the viewer.
 *
 * A scan or tile unit sums the same input four times. Tiling moves the
 * four reads of each chunk closer together. The checksum is one full sum.
 * A chase unit traverses a short dependent ring four times. Its checksum
 * identifies the logical visit order, independent of the array stride.
 * The two types of work have different dependencies. Compare like with like.
 */
#ifdef __APPLE__
#define _DARWIN_C_SOURCE
#else
#define _POSIX_C_SOURCE 200809L
#endif
#include <inttypes.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/utsname.h>
#include <time.h>
#ifdef __APPLE__
#include <pthread.h>
#include <pthread/qos.h>
#include <sys/sysctl.h>
#endif

enum { PASSES = 4, SAMPLES = 9, CAPACITY = 131072 + 4096 };
typedef struct { size_t n, offset, stride, tile; } Case;
static const Case cases[] = {
    {32767, 0, 1, 0}, {32768, 0, 1, 0}, {32769, 0, 1, 0},
    {32784, 0, 1, 0}, {36864, 0, 1, 0},
    {32768, 1, 1, 0}, {32768, 4, 1, 0}, {32768, 16, 1, 0},
    {32769, 0, 1, 16384}, {36864, 0, 1, 18432},
    {8, 0, 4096, 0}, {9, 0, 4096, 0},
    {8, 0, 4112, 0}, {9, 0, 4112, 0}
};
enum { ROWS = sizeof cases / sizeof cases[0] };

static void check(int ok, const char *message) {
    if (!ok) {
        fprintf(stderr, "%s\n", message);
        exit(EXIT_FAILURE);
    }
}

// These fences only constrain the compiler. They do not flush the CPU cache.
// The inner sum can still vectorize. Each new pass must reload the data.
static uint64_t sums(const uint32_t *a, size_t n, size_t tile, size_t units) {
    uint64_t total = 0;
    if (!tile) tile = n;
    for (size_t u = 0; u < units; u++) {
        for (size_t lo = 0; lo < n; lo += tile) {
            size_t hi = lo + tile < n ? lo + tile : n;
            for (int p = 0; p < PASSES; p++) {
                atomic_signal_fence(memory_order_seq_cst);
                uint64_t part = 0;
                for (size_t i = lo; i < hi; i++) part += a[i];
                total += part;
            }
        }
    }
    return total;
}

// Each result is already the next array index. No stride multiply is timed.
static uint32_t chase(const uint32_t *a, size_t steps) {
    uint32_t i = 0;
    for (size_t k = 0; k < steps; k++) i = a[i];
    return i;
}

static uint64_t prepare(uint32_t *a, Case c) {
    uint64_t expected = 0;
    if (c.stride == 1) {
        uint32_t x = 123456789;
        for (size_t i = 0; i < c.n; i++) {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            a[i] = x;
            expected += x;
        }
    } else {
        // Same order at both strides, with a ninth node inserted before 4.
        static const int order8[] = {0, 5, 3, 7, 1, 6, 2, 4};
        static const int order9[] = {0, 5, 3, 7, 1, 6, 2, 8, 4};
        check(c.n == 8 || c.n == 9, "Ring length must be 8 or 9.");
        const int *order = c.n == 8 ? order8 : order9;
        for (size_t k = 0; k < c.n; k++)
            a[order[k] * c.stride] = (uint32_t)(order[(k + 1) % c.n] * c.stride);
        uint32_t i = 0;
        for (size_t k = 0; k < c.n; k++) {
            check(i == order[k] * c.stride, "Invalid ring order.");
            expected = 10 * expected + 1 + i / c.stride;
            i = a[i];
        }
        check(i == 0, "Ring did not return to the start.");
    }
    return expected;
}

static uint64_t now_ns(void) {
    struct timespec t;
    check(clock_gettime(CLOCK_MONOTONIC, &t) == 0, "Clock unavailable.");
    return (uint64_t)t.tv_sec * 1000000000 + (uint64_t)t.tv_nsec;
}

// Warm the exact access pattern, then time enough work to amortize the clock.
static double measure(uint32_t *base, Case c, uint64_t *checksum) {
    check(c.n && c.stride && c.offset + (c.n - 1) * c.stride < CAPACITY,
          "Access outside the test allocation.");
    uint32_t *a = base + c.offset;
    const uint64_t expected = prepare(a, c);
    const size_t target = c.stride == 1 ? 33554432 : 2097152;
    const size_t units = (target + PASSES * c.n - 1) / (PASSES * c.n);
    const size_t passes = units * PASSES;
    if (c.stride == 1) {
        check(sums(a, c.n, c.tile, 1) == expected * PASSES, "Warm sum failed.");
    } else {
        check(chase(a, c.n * PASSES) == 0, "Warm chase failed.");
    }
    const uint64_t start = now_ns();
    atomic_signal_fence(memory_order_seq_cst);
    const uint64_t result = c.stride == 1 ? sums(a, c.n, c.tile, units)
                                         : chase(a, c.n * passes);
    atomic_signal_fence(memory_order_seq_cst);
    const uint64_t elapsed = now_ns() - start;
    check(result == (c.stride == 1 ? expected * passes : 0), "Timed check failed.");
    *checksum = expected;
    return (double)elapsed / (double)passes;
}

static double median(double *v) {
    for (int i = 1; i < SAMPLES; i++) {
        double x = v[i];
        int j = i;
        while (j && v[j - 1] > x) { v[j] = v[j - 1]; j--; }
        v[j] = x;
    }
    return v[SAMPLES / 2];
}

static void cpu_name(char *name, size_t cap) {
    name[0] = 0;
#ifdef __APPLE__
    size_t size = cap;
    if (sysctlbyname("machdep.cpu.brand_string", name, &size, NULL, 0))
        name[0] = 0;
#elif defined(__linux__)
    FILE *f = fopen("/proc/cpuinfo", "r");
    if (f) {
        char line[256];
        while (fgets(line, sizeof line, f)) {
            char *p = strchr(line, ':');
            if (p && strncmp(line, "model name", 10) == 0) {
                p++;
                p += strspn(p, " \t");
                p[strcspn(p, "\r\n")] = 0;
                snprintf(name, cap, "%s", p);
                break;
            }
        }
        fclose(f);
    }
#endif
    if (!name[0]) {
        struct utsname u;
        snprintf(name, cap, "%s", uname(&u) == 0 ? u.machine : "unknown");
    }
    name[cap - 1] = 0;
    for (char *p = name; *p; p++) if (strchr(",\"\r\n", *p)) *p = ' ';
}

int main(void) {
#ifdef __APPLE__
    if (pthread_set_qos_class_self_np(QOS_CLASS_USER_INITIATED, 0))
        fprintf(stderr, "Could not set thread priority. Using the default.\n");
#endif
    char cpu[256];
    cpu_name(cpu, sizeof cpu);
    void *raw = NULL;
    check(posix_memalign(&raw, 16384, CAPACITY * sizeof(uint32_t)) == 0,
          "Could not allocate the test array.");
    double samples[ROWS][SAMPLES];
    uint64_t checksums[ROWS];
    // Discard a complete first round. Rotate the starting row across rounds.
    for (int round = 0; round <= SAMPLES; round++) {
        for (int step = 0; step < ROWS; step++) {
            int row = (step + 5 * round) % ROWS;
            double ns = measure(raw, cases[row], &checksums[row]);
            if (round) samples[row][round - 1] = ns;
        }
    }
    puts("cpu,pattern,n,offset_ints,stride_ints,tile_ints,passes,ns_per_pass,ns_per_value,checksum,virtual_base");
    for (int i = 0; i < ROWS; i++) {
        Case c = cases[i];
        const char *pattern = c.stride > 1 ? "chase" : (c.tile ? "tile" : "scan");
        double ns = median(samples[i]);
        printf("%s,%s,%zu,%zu,%zu,%zu,%d,%.5f,%.7f,%" PRIu64 ",0x%" PRIxPTR "\n",
               cpu, pattern, c.n, c.offset, c.stride, c.tile, PASSES,
               ns, ns / (double)c.n, checksums[i], (uintptr_t)raw);
    }
    free(raw);
    return 0;
}
