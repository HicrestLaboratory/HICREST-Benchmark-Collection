/*
 * The generators, identical in the MPI and Dask tracks.
 *
 * hash (default):
 *   idx = ((t * L + l) * Y + y) * X + x;  h = (idx * 2654435761) mod 2^32;  value = (float)(h >> 8)
 *   The value has 24 bits, so float32 stores it exactly and a misplaced chunk is detected. It does not
 *   compress.
 * smooth (for the zstd cell):
 *   value = (float)(((t >> 3) * 31 + l * 17 + (y >> 4) * 7 + (x >> 4)) mod 2^16)
 *   Integer arithmetic only, so C and NumPy give identical bits. Runs of 16 equal values along lon,
 *   repeated over 16 lat rows and 8 time steps, so it compresses well.
 */
#include "bench.h"

void gen_fill(float *buf, const slab_t *s, const size_t global_shape[4], int smooth)
{
    const uint64_t levels = global_shape[1], lats = global_shape[2], lons = global_shape[3];
    size_t k = 0;

    for (uint64_t t = s->start[0]; t < s->start[0] + s->count[0]; t++)
        for (uint64_t l = s->start[1]; l < s->start[1] + s->count[1]; l++)
            for (uint64_t y = s->start[2]; y < s->start[2] + s->count[2]; y++) {
                if (smooth) {
                    uint64_t base = (t >> 3) * 31 + l * 17 + (y >> 4) * 7;
                    for (uint64_t x = s->start[3]; x < s->start[3] + s->count[3]; x++)
                        buf[k++] = (float)((base + (x >> 4)) & 0xFFFF);
                } else {
                    uint64_t base = ((t * levels + l) * lats + y) * lons;
                    for (uint64_t x = s->start[3]; x < s->start[3] + s->count[3]; x++) {
                        uint32_t h = (uint32_t)((base + x) * 2654435761ULL);
                        buf[k++] = (float)(h >> 8);
                    }
                }
            }
}
