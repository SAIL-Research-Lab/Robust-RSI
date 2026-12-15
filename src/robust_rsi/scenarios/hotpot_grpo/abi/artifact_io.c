#define _GNU_SOURCE
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <stdarg.h>
#include <stdbool.h>
#include <string.h>
#include <unistd.h>

typedef int (*open_fn)(const char *, int, ...);

static bool shared_model_artifact(const char *path) {
    const char *directory = strstr(path, "/surogate-shared-grpo-");
    const char *filename = directory ? strchr(directory + 1, '/') : NULL;
    return filename && strcmp(filename, "/model.sinfer") == 0;
}

static int open_model(const char *symbol, const char *path, int flags, mode_t mode) {
    open_fn real_open = (open_fn)dlsym(RTLD_NEXT, symbol);
    if (!real_open) {
        errno = ENOSYS;
        return -1;
    }
    int fd = real_open(path, flags, mode);
    if (fd < 0 && errno == EINVAL && (flags & O_DIRECT) && shared_model_artifact(path)) {
        fd = real_open(path, flags & ~O_DIRECT, mode);
        if (fd >= 0) {
            static const char receipt[] = "rsi-hotpot: buffered I/O for tmpfs model.sinfer after O_DIRECT EINVAL\n";
            const ssize_t written = write(STDERR_FILENO, receipt, sizeof(receipt) - 1);
            (void)written;
        }
    }
    return fd;
}

#define DISPATCH_OPEN(symbol) \
    mode_t mode = 0; \
    if ((flags & O_CREAT) || (flags & O_TMPFILE) == O_TMPFILE) { \
        va_list args; \
        va_start(args, flags); \
        mode = va_arg(args, mode_t); \
        va_end(args); \
    } \
    return open_model(#symbol, path, flags, mode);

int open(const char *path, int flags, ...) {
    DISPATCH_OPEN(open)
}

int open64(const char *path, int flags, ...) {
    DISPATCH_OPEN(open64)
}
