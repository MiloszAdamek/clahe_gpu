
import numpy as np
from clahe import MyCLAHE


# CLAHE z oknem przesuwnym, wykorzystuje metode _lut() z MyCLAHE
class SlidingWindowCLAHE(MyCLAHE):

    def __init__(self, clip_limit=2.0, window_size=(33, 33)):
        super().__init__(clip_limit=clip_limit)

        win_h, win_w = window_size

        # Sprawdzenie, czy wymiary okna sa dodatnie i nieparzyste
        if win_h < 1 or win_w < 1 or win_h % 2 == 0 or win_w % 2 == 0:
            raise ValueError("Wymiary okna musza byc dodatnie i nieparzyste.")

        self.window_size = (win_h, win_w)

    def apply(self, img):

        # Sprawdzenie formatu obrazu (skala szarosci, 8 bitow)
        if img.ndim != 2 or img.dtype != np.uint8:
            raise ValueError("Oczekiwany obraz 8-bitowy w skali szarosci.")

        height, width = img.shape
        win_h, win_w = self.window_size

        # Rozmiar dodatkowego obszaru wokol obrazu
        pad_y = win_h // 2
        pad_x = win_w // 2

        # Rozszerzenie obrazu przez odbicie pikseli na krawedziach
        padded = np.pad(
            img,
            ((pad_y, pad_y), (pad_x, pad_x)),
            mode="reflect"
        )

        # Przygotowanie obrazu wynikowego
        result = np.empty_like(img)

        # Przejscie przez wszystkie piksele obrazu
        for y in range(height):
            for x in range(width):

                # Pobranie lokalnego okna wokol aktualnego piksela
                window = padded[
                    y:y + win_h,
                    x:x + win_w
                ]

                # Obliczenie histogramu, clip limit, CDF i LUT
                lut = self._lut(window)

                # Zmiana jasnosci tylko centralnego piksela
                result[y, x] = np.uint8(lut[img[y, x]])

        # Zwrocenie przetworzonego obrazu
        return result
