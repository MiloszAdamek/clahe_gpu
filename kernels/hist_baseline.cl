// Kernel 1 (Baseline): 1 work-group = 1 kafelek (tile)
// Kontrakt buforow:
//   img        - obraz wejsciowy (height * width), uchar
//   luts       - wyjsciowe tablice LUT (tile_y * tile_x * BINS), float
//   width, height, tile_w, tile_h, tile_x, tile_y, clip_limit

#ifndef BINS
#define BINS 256
#endif

__kernel void clahe_hist_baseline(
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
    // 1. Wyzerowac histogram w pamieci __local (BINS elementow)
    // 2. Zliczyc piksele kafelka przez atomic_inc
    // 3. Przyciac histogram (beta) i rozdzielic nadmiar (excess)
    // 4. Policzyc CDF (prefix sum) i zapisac przeskalowany LUT do luts[...]

    // Stub: identycznosciowy LUT (zeby potok uruchamial sie od razu)
    __global float *tile_lut = luts + (ty * tile_x + tx) * BINS;
    for (int i = get_local_id(0); i < BINS; i += get_local_size(0)) {
        tile_lut[i] = (float)i;
    }
}
