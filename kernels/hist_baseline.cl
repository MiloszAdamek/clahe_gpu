/// Kernel 1 (Baseline): 1 work-group = 1 kafelek (tile)
/// Kontrakt buforow:
///   img        - obraz wejsciowy (height * width), uchar
///   luts       - wyjsciowe tablice LUT (tile_y * tile_x * BINS), float
///   width, height, tile_w, tile_h, tile_x, tile_y, clip_limit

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

    // Identyfikator work-itemu w grupie
    const int lid = get_local_id(0);
    const int group_size = get_local_size(0);

    // Rozmiar kafelka i jego pozycja w obrazie
    const int M = tile_w * tile_h;
    const int start_x = tx * tile_w;
    const int start_y = ty * tile_h;

    // Wspolny histogram i licznik nadmiaru dla work-group
    __local uint hist[BINS];
    __local uint excess;


    // ========================================================
    // 1. ZEROWANIE HISTOGRAMU
    // ========================================================

    for (int i = lid; i < BINS; i += group_size) {
        hist[i] = 0;
    }

    if (lid == 0) {
        excess = 0;
    }

    barrier(CLK_LOCAL_MEM_FENCE);


    // ========================================================
    // 2. ROWNOLEGLE ZLICZANIE HISTOGRAMU
    // ========================================================

    // Work-itemy wspolnie przetwarzaja piksele kafelka.
    // Atomic zapewnia poprawne zliczanie tych samych jasnosci.
    for (int i = lid; i < M; i += group_size) {
        const int x = start_x + i % tile_w;
        const int y = start_y + i / tile_w;

        const uchar value = img[y * width + x];

        atomic_inc((volatile __local uint *)&hist[value]);
    }

    barrier(CLK_LOCAL_MEM_FENCE);


    // ========================================================
    // 3. CLIP LIMIT - PRZYCINANIE HISTOGRAMU
    // ========================================================

    // Maksymalna liczba zliczen w jednym przedziale
    const uint beta = max(
        (uint)(clip_limit * (float)M / (float)BINS),
        (uint)1
    );

    // Przycinamy histogram i sumujemy nadmiar
    for (int i = lid; i < BINS; i += group_size) {
        const uint count = hist[i];

        if (count > beta) {
            hist[i] = beta;

            atomic_add(
                (volatile __local uint *)&excess,
                count - beta
            );
        }
    }

    barrier(CLK_LOCAL_MEM_FENCE);


    // ========================================================
    // 4. REDYSTRYBUCJA NADMIARU
    // ========================================================

    // Rownomierny podzial nadmiaru na 256 przedzialow
    const uint share = excess / BINS;
    const uint remainder = excess % BINS;

    const uint step = remainder
        ? max((uint)(BINS / remainder), (uint)1)
        : 1;

    for (int i = lid; i < BINS; i += group_size) {
        hist[i] += share;

        // Rozlozenie pozostalej reszty histogramu
        if (remainder &&
            ((uint)i % step == 0) &&
            ((uint)i / step < remainder)) {
            hist[i] += 1;
        }
    }

    barrier(CLK_LOCAL_MEM_FENCE);


    // ========================================================
    // 5. CDF I UTWORZENIE LUT
    // ========================================================

    // W wersji baseline CDF liczy jeden work-item.
    // Pozostale work-itemy zakonczyly juz swoja prace.
    if (lid == 0) {

        __global float *tile_lut =
            luts + (ty * tile_x + tx) * BINS;

        ulong cumulative = 0;
        const ulong denominator = (ulong)M;

        for (int i = 0; i < BINS; ++i) {
            // Skumulowany histogram (CDF)
            cumulative += (ulong)hist[i];

            // Przeskalowanie CDF do zakresu 0-255
            const ulong numerator =
                cumulative * (BINS - 1);

            ulong mapped = numerator / denominator;
            const ulong rem = numerator % denominator;

            // Zaokraglenie jak np.round() w Pythonie
            if (2 * rem > denominator ||
                (2 * rem == denominator && (mapped & 1UL))) {
                ++mapped;
            }

            // Zapis LUT danego kafelka do pamieci globalnej
            tile_lut[i] =
                (float)min(mapped, (ulong)(BINS - 1));
        }
    }
}
