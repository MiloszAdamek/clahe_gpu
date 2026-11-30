// Kernel 1 (optymalizacja na podstawie artykułu - Gomez-Luna et al. 2013): 
// R-per-block sub-histograms
// Flagi budowania: -D BINS=256 -D R=<wspolczynnik_replikacji>

#ifndef BINS
#define BINS 256
#endif

#ifndef R
#define R 8
#endif

__kernel void clahe_hist_r_per_block(
    __global const uchar *img,
    __global float *luts,
    const int width,
    const int height,
    const int tile_w,
    const int tile_h,
    const int tile_x,
    const int tile_y,
    const float clip_limit
) {
    const int tx = get_group_id(0);
    const int ty = get_group_id(1);
    if (tx >= tile_x || ty >= tile_y) {
        return;
    }

    // TODO (Osoba 2):
    // 1. Zaalokowac R pod-histogramow w __local z paddingiem +1: [(BINS + 1) * R]
    // 2. Zliczyc piksele z przeplatanym odczytem (interleaved read access)
    // 3. Zredukowac R pod-histogramow do jednego
    // 4. Clipping + redystrybucja + CDF -> zapis do luts[...]

    // Stub: identycznosciowy LUT
    __global float *tile_lut = luts + (ty * tile_x + tx) * BINS;
    for (int i = get_local_id(0); i < BINS; i += get_local_size(0)) {
        tile_lut[i] = (float)i;
    }
}
