// Embed the interpreter in the bundle's main process so Cocoa receives
// Finder events and uses the application's icon, name and menu bar.
#include <dlfcn.h>
#include <limits.h>
#include <mach-o/dyld.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

static int fail(const char *reason) {
    fprintf(stderr, "SAGO Desktop: %s\n", reason);
    if (!isatty(STDERR_FILENO)) {
        execl("/usr/bin/osascript", "osascript", "-e",
              "display alert \"SAGO Desktop\" message \"Launch failed. See ~/Library/Logs/SAGO Desktop.log\" as critical", NULL);
    }
    return 1;
}

int main(int argc, char **argv) {
    char executable[PATH_MAX], home[PATH_MAX], library[PATH_MAX], script[PATH_MAX];
    uint32_t size = sizeof(executable);
    const char *user = getenv("HOME");
    if (!isatty(STDERR_FILENO) && user) {
        char log[PATH_MAX];
        if (snprintf(log, sizeof(log), "%s/Library/Logs/SAGO Desktop.log", user) < PATH_MAX) {
            FILE *fp = fopen(log, "a");
            if (fp) {
                dup2(fileno(fp), STDERR_FILENO);
                dup2(fileno(fp), STDOUT_FILENO);
                fclose(fp);
            }
        }
    }
    if (_NSGetExecutablePath(executable, &size) || !strrchr(executable, '/'))
        return fail("Cannot locate executable");
    *strrchr(executable, '/') = 0;
    if (snprintf(home, sizeof(home), "%s/../Resources/python", executable) >= PATH_MAX ||
        snprintf(library, sizeof(library), "%s/lib/libpython3.11.dylib", home) >= PATH_MAX ||
        snprintf(script, sizeof(script), "%s/../Resources/sago/run.py", executable) >= PATH_MAX)
        return fail("Bundle path is too long");

    unsetenv("PYTHONPATH");
    unsetenv("PYTHONEXECUTABLE");
    unsetenv("__PYVENV_LAUNCHER__");
    unsetenv("QT_PLUGIN_PATH");
    unsetenv("QT_QPA_PLATFORM_PLUGIN_PATH");
    setenv("PYTHONHOME", home, 1);
    void *python = dlopen(library, RTLD_NOW | RTLD_GLOBAL);
    if (!python) return fail(dlerror());
    int (*run)(int, char **) = dlsym(python, "Py_BytesMain");
    if (!run) return fail(dlerror());

    char **args = calloc((size_t)argc + 7, sizeof(*args));
    if (!args) return fail("Out of memory");
    int n = 0;
    args[n++] = argv[0];
    args[n++] = "-B";
    args[n++] = "-s";
    args[n++] = "-P";
    args[n++] = "-X";
    args[n++] = "utf8";
    args[n++] = script;
    for (int i = 1; i < argc; i++)
        if (strncmp(argv[i], "-psn_", 5)) args[n++] = argv[i];
    int status = run(n, args);
    free(args);
    return status ? fail("Application exited with an error") : 0;
}
