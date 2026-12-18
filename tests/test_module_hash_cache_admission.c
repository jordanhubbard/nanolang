/* I admit only a regular, positive-size hash record before sizing an
 * allocation from it (#1252). A directory once reached malloc with an
 * apparent size of 0x8000000000000000 under ASan. */
#include "../src/module_builder.c"
#include <assert.h>

static char record[4096];

static void make_parents(const char *path) {
    char buf[4096];
    snprintf(buf, sizeof(buf), "%s", path);
    for (char *p = buf + 1; *p; p++) {
        if (*p != '/') continue;
        *p = '\0';
        assert(mkdir(buf, 0700) == 0 || errno == EEXIST);
        *p = '/';
    }
}

static void write_record(const char *text) {
    FILE *f = fopen(record, "wb");
    assert(f);
    assert(fputs(text, f) >= 0);
    assert(fclose(f) == 0);
}

static int next_fd(void) {
    int fd = open("/dev/null", O_RDONLY);
    assert(fd >= 0);
    close(fd);
    return fd;
}

static void expect(const char *module_dir, bool admitted, const char *label) {
    int before = next_fd();
    cJSON *root = load_hash_cache(module_dir);
    if (admitted) {
        assert(root && cJSON_IsObject(root));
        cJSON *item = cJSON_GetObjectItemCaseSensitive(root, "module.json");
        assert(cJSON_IsString(item) && strcmp(item->valuestring, "7") == 0);
    } else {
        assert(root == NULL);
    }
    cJSON_Delete(root);
    assert(next_fd() == before);  /* I release my descriptor on every path. */
    printf("  %s: %s\n", label, admitted ? "admitted" : "refused");
}

int main(void) {
    alarm(30);  /* A loader that blocks opening a writerless FIFO fails, not hangs. */
    char dir[] = "/tmp/nanolang-hash-cache-XXXXXX";
    assert(mkdtemp(dir));
    char *path = hash_cache_path(dir);
    assert(path && strlen(path) < sizeof(record));
    snprintf(record, sizeof(record), "%s", path);
    free(path);
    make_parents(record);

    expect(dir, false, "missing");
    write_record("{\"module.json\":\"7\"}");
    expect(dir, true, "regular");
    write_record("");
    expect(dir, false, "empty");
    write_record("{");
    expect(dir, false, "corrupt");

    char target[4200];
    snprintf(target, sizeof(target), "%s.target", record);
    FILE *f = fopen(target, "wb");
    assert(f && fputs("{\"module.json\":\"7\"}", f) >= 0 && fclose(f) == 0);
    assert(unlink(record) == 0 && symlink(target, record) == 0);
    expect(dir, true, "symlink to regular");
    assert(unlink(target) == 0);
    expect(dir, false, "dangling symlink");
    assert(unlink(record) == 0);

    assert(mkdir(record, 0700) == 0);
    expect(dir, false, "directory");
    assert(rmdir(record) == 0);

    assert(mkfifo(record, 0600) == 0);
    expect(dir, false, "fifo without writer");
    assert(unlink(record) == 0);

    char cmd[4400];
    snprintf(cmd, sizeof(cmd), "rm -rf '%s'", dir);
    assert(system(cmd) == 0);
    puts("I refused missing, empty, corrupt, dangling, directory and FIFO hash records and admitted regular ones.");
    return 0;
}
