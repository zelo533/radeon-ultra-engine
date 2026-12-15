// LD_PRELOAD shim for the "mall" experiment: adds the kernel's per-mapping "do not allocate in the memory-attached last
// level cache" flag (AMDGPU_VM_PAGE_NOALLOC, uapi amdgpu_drm.h; the card's Infinity Cache) to every GPU virtual-address MAP of a
// buffer whose size is in a window (default: at least 512 MiB). Nothing else is changed. A user-space experiment: it is not part
// of the engine. If the kernel rejects the flag (EINVAL) the map is repeated without it and one line is printed.
//
//   NOALLOC_MIN_MB   smallest mapping that gets the flag, in MiB (default 512)
//   NOALLOC_MAX_MB   mappings of this size or larger do not get it (default: no limit)
//   NOALLOC_VERBOSE  1 = print one line for every mapping that got the flag
//   NOALLOC_LOG      set = print every mapping of 4 MiB or more with its flags (to see what a program maps)
//
// build: make (in spike/bw) -> build/mall_shim.so; use: LD_PRELOAD=$PWD/build/mall_shim.so NOALLOC_MIN_MB=1024 program ...
#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <stdarg.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <sys/ioctl.h>

#define AMDGPU_VM_PAGE_NOALLOC (1u << 9)
#define AMDGPU_VA_OP_MAP 1u
#define DRM_AMDGPU_GEM_VA_NR 0x48   // DRM_COMMAND_BASE (0x40) + DRM_AMDGPU_GEM_VA (0x08)

struct gem_va_head { uint32_t handle, pad, operation, flags; uint64_t va_address, offset_in_bo, map_size; };

int ioctl(int fd, unsigned long req, ...) {
    static int (*real)(int, unsigned long, ...);
    static long min_mb = -1, max_mb = 0; static int verbose = -1, log_all = 0, refused = 0;
    if (!real) real = dlsym(RTLD_NEXT, "ioctl");
    if (min_mb < 0) {
        const char *e = getenv("NOALLOC_MIN_MB"); min_mb = e ? atol(e) : 512;
        const char *mx = getenv("NOALLOC_MAX_MB"); max_mb = mx ? atol(mx) : 1l << 40;
        const char *v = getenv("NOALLOC_VERBOSE"); verbose = v ? atoi(v) : 0;
        log_all = getenv("NOALLOC_LOG") != NULL;
    }
    va_list ap; va_start(ap, req); void *arg = va_arg(ap, void *); va_end(ap);
    if (_IOC_TYPE(req) == 'd' && _IOC_NR(req) == DRM_AMDGPU_GEM_VA_NR && arg) {
        struct gem_va_head *a = arg;
        if (log_all && a->operation == AMDGPU_VA_OP_MAP && a->map_size >= (4ull << 20))
            fprintf(stderr, "mall_shim: MAP %llu KiB at 0x%llx flags 0x%x\n", (unsigned long long)(a->map_size >> 10), (unsigned long long)a->va_address, a->flags);
        if (!refused && a->operation == AMDGPU_VA_OP_MAP && a->map_size >= (uint64_t)min_mb << 20 && a->map_size < (uint64_t)max_mb << 20 && !(a->flags & AMDGPU_VM_PAGE_NOALLOC)) {
            const uint32_t old = a->flags;
            a->flags |= AMDGPU_VM_PAGE_NOALLOC;
            int r = real(fd, req, arg);
            if (r < 0 && errno == EINVAL) {      // an older kernel: do not ask again, and map as the program asked
                refused = 1; a->flags = old;
                fprintf(stderr, "mall_shim: the kernel refused the no-allocate flag (EINVAL); mapping without it from now on\n");
                return real(fd, req, arg);
            }
            if (verbose) fprintf(stderr, "mall_shim: NOALLOC on map of %llu MiB at 0x%llx\n", (unsigned long long)(a->map_size >> 20), (unsigned long long)a->va_address);
            return r;
        }
    }
    return real(fd, req, arg);
}
