// Kernel 2: Interpolacja biliniowa (1 work-item = 1 piksel)
//   img    - obraz wejsciowy (height * width), uchar
//   luts   - tablice LUT z kernela 1 (tile_y * tile_x * BINS), float
//   out    - obraz wyjsciowy (height * width), uchar
//   width, height, tile_w, tile_h, tile_x, tile_y



#pragma OPENCL EXTENSION cl_khr_fp64 : enable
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
    const double fx = (double)x / (double)tile_w - 0.5;
    const double fy = (double)y / (double)tile_h - 0.5;

    const int ix = (int)floor(fx);
    const int iy = (int)floor(fy);

    // Wagi interpolacji
    const double xa = fx - (double)ix;
    const double ya = fy - (double)iy;

    // 3. Indeksy czterech sasiednich kafelkow
    // clamp obsluguje rowniez brzegi i rogi obrazu
    const int x1 = clamp(ix,     0, tile_x - 1);
    const int x2 = clamp(ix + 1, 0, tile_x - 1);
    const int y1 = clamp(iy,     0, tile_y - 1);
    const int y2 = clamp(iy + 1, 0, tile_y - 1);

    // 4. Pobranie czterech wartosci LUT
    // Kazda odpowiada oryginalnej jasnosci piksela
    const double a = (double)luts[
        (y1 * tile_x + x1) * BINS + intensity
    ];

    const double b = (double)luts[
        (y1 * tile_x + x2) * BINS + intensity
    ];

    const double c = (double)luts[
        (y2 * tile_x + x1) * BINS + intensity
    ];

    const double d = (double)luts[
        (y2 * tile_x + x2) * BINS + intensity
    ];

    // 5. Interpolacja dwuliniowa
    // Najpierw poziomo, nastepnie pionowo
    const double top = a + xa * (b - a);
    const double bot = c + xa * (d - c);
    const double result = top + ya * (bot - top);

    // 6. Zaokraglenie i zapis nowej jasnosci
    out[idx] = convert_uchar_sat_rte(result);
}