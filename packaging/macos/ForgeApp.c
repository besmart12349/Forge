#include <limits.h>
#include <spawn.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/wait.h>
#include <unistd.h>

extern char **environ;

int main(int argc, char **argv) {
    if (argc < 1 || !argv[0]) return 1;
    char executable[PATH_MAX];
    if (!realpath(argv[0], executable)) return 1;
    char *macos = strrchr(executable, '/');
    if (!macos) return 1;
    *macos = '\0';
    char *contents = strrchr(executable, '/');
    if (!contents) return 1;
    *contents = '\0';

    char launcher[PATH_MAX];
    if (snprintf(launcher, sizeof launcher, "%s/Resources/ForgeLauncher.py", executable) >= (int)sizeof launcher) return 1;

    const char *home = getenv("HOME");
    char path[PATH_MAX * 2];
    snprintf(path, sizeof path,
             "/opt/homebrew/bin:/usr/local/bin:%s/.pyenv/shims:%s/.local/bin:/Library/Frameworks/Python.framework/Versions/3.13/bin:/Library/Frameworks/Python.framework/Versions/3.12/bin:/Library/Frameworks/Python.framework/Versions/3.11/bin:/usr/bin:/bin:/usr/sbin:/sbin",
             home ? home : "", home ? home : "");
    setenv("PATH", path, 1);

    char *const args[] = {"/usr/bin/env", "python3.11", launcher, NULL};
    pid_t child;
    int error = posix_spawn(&child, "/usr/bin/env", NULL, NULL, args, environ);
    if (error != 0) return error;
    int status = 0;
    while (waitpid(child, &status, 0) < 0) {}
    return WIFEXITED(status) ? WEXITSTATUS(status) : 1;
}
