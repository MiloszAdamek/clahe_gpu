import numpy as np

class MyCLAHE:
    def __init__(self, clip_limit=2.0, tile_grid_size=(8, 8)):
        self.clip_limit = clip_limit
        self.tile_grid_size = tile_grid_size

    def _lut(self, tile):
        N = 256
        hist = np.bincount(tile.ravel(), minlength=N).astype(np.int64)
        M = tile.size
        beta = max(int(self.clip_limit * M / N), 1)
        excess = np.maximum(hist - beta, 0).sum()
        hist = np.minimum(hist, beta)
        hist += excess // N                            # część całkowita
        r = excess % N
        if r:                                          # reszta
            hist[::max(N // r, 1)][:r] += 1
        cdf = np.cumsum(hist)
        return np.clip(np.round(cdf * (N - 1) / M), 0, N - 1).astype(np.float32)

    def apply(self, img):
        tx, ty = self.tile_grid_size
        h, w = img.shape
        if h % ty == 0 and w % tx == 0:
            ph = pw = 0
        else:
            # Gdy którykolwiek wymiar się nie dzieli, dopełniany jest
            # każdy o (t - n % t), czyli o pełne t także gdy wymiar już się dzielił.
            ph, pw = ty - h % ty, tx - w % tx
        th, tw = (h + ph) // ty, (w + pw) // tx
        p = np.pad(img, ((0, ph), (0, pw)), mode="reflect")

        luts = np.empty((ty, tx, 256), np.float32)
        for i in range(ty):
            for j in range(tx):
                luts[i, j] = self._lut(p[i*th:(i+1)*th, j*tw:(j+1)*tw])

        # współrzędne względem środków
        fy = np.arange(h) / th - 0.5
        fx = np.arange(w) / tw - 0.5
        y1 = np.floor(fy).astype(int); ya = (fy - y1)[:, None]
        x1 = np.floor(fx).astype(int); xa = (fx - x1)[None, :]
        y2 = np.clip(y1 + 1, 0, ty - 1); y1 = np.clip(y1, 0, ty - 1)
        x2 = np.clip(x1 + 1, 0, tx - 1); x1 = np.clip(x1, 0, tx - 1)

        Y1, Y2 = y1[:, None], y2[:, None]
        X1, X2 = x1[None, :], x2[None, :]
        a = luts[Y1, X1, img]; b = luts[Y1, X2, img]
        c = luts[Y2, X1, img]; d = luts[Y2, X2, img]
        top = a + xa * (b - a)
        bot = c + xa * (d - c)
        out = top + ya * (bot - top)
        return np.clip(np.round(out), 0, 255).astype(np.uint8)