#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>

int main(int argc, char **argv) {
    if (argc != 3) { fprintf(stderr, "Usage: %s <in.html> <out.h>\n", argv[0]); return 2; }
    FILE *fi = fopen(argv[1], "rb");
    if (!fi) { perror("fopen in"); return 1; }
    fseek(fi, 0, SEEK_END);
    long sz = ftell(fi);
    fseek(fi, 0, SEEK_SET);
    uint8_t *buf = (uint8_t *)malloc((size_t)sz);
    if (fread(buf, 1, (size_t)sz, fi) != (size_t)sz) { perror("fread"); return 1; }
    fclose(fi);

    /* Enforce zero U+2014 / U+2013 bytes inside web_ui.html before embedding! */
    for (long i = 0; i + 2 < sz; i++) {
        if (buf[i] == 0xE2 && buf[i+1] == 0x80 && (buf[i+2] == 0x93 || buf[i+2] == 0x94)) {
            fprintf(stderr, "FATAL: banned dash U+%04X at byte %ld of %s\n",
                    buf[i+2] == 0x94 ? 0x2014 : 0x2013, i, argv[1]);
            free(buf);
            return 3;
        }
    }

    FILE *fo = fopen(argv[2], "wb");
    if (!fo) { perror("fopen out"); free(buf); return 1; }
    fprintf(fo, "/* Auto-generated from %s (%ld bytes, 0 banned dashes) */\n", argv[1], sz);
    fprintf(fo, "#ifndef NVCODEC_WEB_UI_H\n#define NVCODEC_WEB_UI_H\n");
    fprintf(fo, "static const unsigned char WEB_UI_HTML[%ld] = {\n", sz + 1);
    for (long i = 0; i < sz; i++) {
        if ((i % 16) == 0) fprintf(fo, "  ");
        fprintf(fo, "0x%02x,", buf[i]);
        if ((i % 16) == 15) fprintf(fo, "\n");
    }
    fprintf(fo, " 0x00\n};\n#endif\n");
    fclose(fo);
    free(buf);
    return 0;
}
