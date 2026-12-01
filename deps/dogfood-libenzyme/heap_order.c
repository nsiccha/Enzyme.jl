// LD_PRELOAD shim for check-heap-order.sh: places allocations so that the
// relative order of heap objects, and with NOREUSE=1 their absolute addresses,
// differ between runs with different seeds. A pass whose output is a function
// of its input writes the same module under every seed.
//
// SCRAMBLE_SEED=<n>  serve each allocation, at random, from glibc or from a
//                    bump arena mapped above the brk heap (never reused).
// NOREUSE=1          serve every allocation from one of two bump arenas, so no
//                    address is ever reused.
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
extern void *__libc_malloc(size_t);
extern void __libc_free(void *);
extern void *__libc_realloc(void *, size_t);
extern void *__libc_calloc(size_t, size_t);
static size_t (*libc_usable)(void *) = 0;
static size_t usable(void *p) {
  if (!libc_usable)
    libc_usable = (size_t(*)(void *))dlsym(RTLD_NEXT, "malloc_usable_size");
  return libc_usable(p);
}
static char *A = 0, *Acur, *Aend, *B = 0, *Bcur;
static uint64_t state = 0;
static int init = 0, on = 0, noreuse = 0;
static void setup(void) {
  init = 1;
  const char *s = getenv("SCRAMBLE_SEED");
  noreuse = getenv("NOREUSE") != 0;
  if (!s && !noreuse)
    return;
  on = 1;
  state = (s ? strtoull(s, 0, 10) : 7) * 0x9E3779B97F4A7C15ULL + 1;
  size_t size = (size_t)16 << 30;
  A = mmap(0, size, PROT_READ | PROT_WRITE,
           MAP_PRIVATE | MAP_ANONYMOUS | MAP_NORESERVE, -1, 0);
  Acur = A;
  Aend = A + size;
  B = A + size / 2;
  Bcur = B;
}
static int coin(void) {
  state ^= state << 13;
  state ^= state >> 7;
  state ^= state << 17;
  return state & 1;
}
static int arena(void *p) { return A && (char *)p >= A && (char *)p < Aend; }
static void *bump(size_t s) {
  size_t n = ((s + 15) & ~(size_t)15) + 16;
  char *p;
  if (coin()) {
    p = Acur;
    Acur += n;
  } else {
    p = Bcur;
    Bcur += n;
  }
  *(size_t *)p = s;
  return p + 16;
}
void *malloc(size_t s) {
  if (!init)
    setup();
  if (on && (noreuse || coin()))
    return bump(s);
  return __libc_malloc(s);
}
void free(void *p) {
  if (p && !arena(p))
    __libc_free(p);
}
void *calloc(size_t a, size_t b) {
  if (!init)
    setup();
  if (on && (noreuse || coin()))
    return bump(a * b); // fresh anonymous memory is zero
  return __libc_calloc(a, b);
}
size_t malloc_usable_size(void *p) {
  return arena(p) ? *(size_t *)((char *)p - 16) : usable(p);
}
void *realloc(void *p, size_t s) {
  if (!init)
    setup();
  if (!p)
    return malloc(s);
  if (arena(p) || (on && (noreuse || coin()))) {
    size_t old = arena(p) ? *(size_t *)((char *)p - 16) : usable(p);
    void *q = bump(s);
    memcpy(q, p, old < s ? old : s);
    if (!arena(p))
      __libc_free(p);
    return q;
  }
  return __libc_realloc(p, s);
}
