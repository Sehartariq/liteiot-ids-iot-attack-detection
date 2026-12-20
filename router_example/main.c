/*
 * Tiny demo of the LiteIoT model in C, the way it would run on a router.
 *
 * 1. Train first:  python main.py train
 * 2. Copy outputs/router/level8/liteiot_model.c and liteiot_model.h next to this file
 *    (or level2 / level34).
 * 3. Build and run:
 *      gcc -O2 main.c liteiot_model.c -lm -o liteiot
 *      echo "v1,v2,...,v20" | ./liteiot
 *    Give the raw feature values in the order listed in liteiot_model.h, comma separated.
 *    For a router (e.g. OpenWrt on MIPS/ARM) use that platform's cross compiler instead of gcc.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "liteiot_model.h"

int main(void) {
    char line[8192];
    while (fgets(line, sizeof line, stdin)) {
        float x[LITEIOT_N_FEATURES];
        int n = 0;
        for (char *tok = strtok(line, ",\n"); tok && n < LITEIOT_N_FEATURES; tok = strtok(NULL, ",\n"))
            x[n++] = strtof(tok, NULL);
        if (n != LITEIOT_N_FEATURES) {
            fprintf(stderr, "expected %d values, got %d\n", LITEIOT_N_FEATURES, n);
            continue;
        }
        printf("%s\n", LITEIOT_CLASS_NAMES[liteiot_predict(x)]);
    }
    return 0;
}
