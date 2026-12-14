// Kernel 2: Interpolacja biliniowa (1 work-item = 1 piksel)
//   img    - obraz wejsciowy (height * width), uchar
//   luts   - tablice LUT z kernela 1 (tile_y * tile_x * BINS), float
//   out    - obraz wyjsciowy (height * width), uchar
//   width, height, tile_w, tile_h, tile_x, tile_y



// #pragma OPENCL EXTENSION cl_khr_fp64 : enable
#pragma OPENCL FP_CONTRACT OFF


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
    // 1. Jeden work-item przetwarza jeden piksel
    const int x = (int)get_global_id(0);
    const int y = (int)get_global_id(1);

    if (x >= width || y >= height)
        return;

    const int idx = y * width + x;
    const int intensity = (int)img[idx];

    // 2. Pozycja piksela wzgledem srodkow kafelkow
    const float fx = (float)x / (float)tile_w - 0.5f;
    const float fy = (float)y / (float)tile_h - 0.5f;

    const int ix = (int)floor(fx);
    const int iy = (int)floor(fy);

    // Wagi interpolacji
    const float xa = fx - (float)ix;
    const float ya = fy - (float)iy;

    // 3. Indeksy czterech sasiednich kafelkow
    // clamp obsluguje rowniez brzegi i rogi obrazu
    const int x1 = clamp(ix,     0, tile_x - 1);
    const int x2 = clamp(ix + 1, 0, tile_x - 1);
    const int y1 = clamp(iy,     0, tile_y - 1);
    const int y2 = clamp(iy + 1, 0, tile_y - 1);

    // 4. Pobranie czterech wartosci LUT
    // Kazda odpowiada oryginalnej jasnosci piksela
    const float a = (float)luts[
        (y1 * tile_x + x1) * BINS + intensity
    ];

    const float b = (float)luts[
        (y1 * tile_x + x2) * BINS + intensity
    ];

    const float c = (float)luts[
        (y2 * tile_x + x1) * BINS + intensity
    ];

    const float d = (float)luts[
        (y2 * tile_x + x2) * BINS + intensity
    ];

    // 5. Interpolacja dwuliniowa
    // Najpierw poziomo, nastepnie pionowo
    const float top = a + xa * (b - a);
    const float bot = c + xa * (d - c);
    const float result = top + ya * (bot - top);

    // 6. Zaokraglenie i zapis nowej jasnosci
    out[idx] = convert_uchar_sat_rte(result);
}