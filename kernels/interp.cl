// Kernel 2: Interpolacja biliniowa (1 work-item = 1 piksel)
//   img    - obraz wejsciowy (height * width), uchar
//   luts   - tablice LUT z kernela 1 (tile_y * tile_x * BINS), float
//   out    - obraz wyjsciowy (height * width), uchar
//   width, height, tile_w, tile_h, tile_x, tile_y

#ifndef BINS
#define BINS 256
#endif

__kernel void clahe_interp(
    __global const uchar *img,
    __global const float *luts,
    __global uchar *out,
    const int width,
    const int height,
    const int tile_w,
    const int tile_h,
    const int tile_x,
    const int tile_y
) {
    const int x = get_global_id(0);
    const int y = get_global_id(1);
    if (x >= width || y >= height) {
        return;
    }

    // TODO (Osoba 3):
    // 1. Wyznaczyc 4 sasiednie kafelki (x1, x2, y1, y2) i wagi (xa, ya) ze strefami IR/BR/CR
    // 2. Odczytac 4 wartosci z luts[...] dla jasnosci img[y * width + x]
    // 3. Obliczyc interpolacje biliniowa (np. 3x fma/mix wg Rezy) i zapisac do out[...]

    // Kopiowanie bez zmian, test
    const int idx = y * width + x;
    out[idx] = img[idx];
}
