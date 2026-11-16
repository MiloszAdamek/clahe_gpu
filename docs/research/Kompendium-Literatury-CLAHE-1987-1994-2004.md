# Algorytm CLAHE: Podstawy teoretyczne, klasyczna implementacja oraz metody optymalizacji

Niniejsze opracowanie stanowi podsumowanie teoretyczne i implementacyjne algorytmu **CLAHE** (*Contrast Limited Adaptive Histogram Equalization*) na podstawie kluczowych pozycji literatury przedmiotu. Dokument omawia genezę metody, jej tradycyjny model matematyczny oraz kierunki optymalizacji obliczeniowej – zarówno na poziomie sprzętowym (potoki VLSI/FPGA), jak i masowo równoległym (architektury GPU w standardach CUDA/OpenCL).

---

## 1\. Czym jest CLAHE? Geneza i zasada działania

Wyrównywanie histogramu (*Histogram Equalization* – **HE**) to klasyczna metoda poprawy kontrastu obrazu, której celem jest takie przekształcenie jasności pikseli, aby wynikowy histogram był zbliżony do rozkładu jednostajnego (Jain, 1989; Gonzalez i Woods, 1993). Standardowe podejście globalne wyznacza jedną funkcję mapującą (opartą na dystrybuancie – CDF) dla całego obrazu. Założenie to zawodzi w przypadku obrazów, w których rozkład poziomów szarości zmienia się znacząco między poszczególnymi obszarami (np. zdjęcia rentgenowskie, obrazy z kamer samochodowych w nocy).

Rozwiązaniem tego problemu stało się adaptacyjne wyrównywanie histogramu (**AHE** – *Adaptive Histogram Equalization*), rozwijane niezależnie m.in. przez Ketchama i in. (1976), Hummela (1977) oraz Pizera i in. (1983, 1987). W pełnym podejściu AHE mapowanie dla każdego piksela wyznaczane jest na podstawie lokalnego histogramu jego bezpośredniego otoczenia, co jednak wymaga ogromnego nakładu obliczeniowego – operację tworzenia i całkowania histogramu należy powtórzyć dla każdego piksela obrazu osobno (Reza, 2004).

Algorytm **CLAHE** (*Contrast Limited Adaptive Histogram Equalization*), zaproponowany przez Pizera i in. (1987) oraz szczegółowo sformalizowany przez Zuidervelda (1994), wprowadza dwa fundamentalne usprawnienia względem klasycznego AHE:

1. **Podział na regiony kontekstowe i interpolację biliniową:** Zamiast liczyć histogram dla otoczenia każdego piksela, obraz dzielony jest na siatkę niepokrywających się prostokątnych bloków (kafelków / *contextual regions*), np. siatkę $8\times 8$ bloków o wymiarach $64\times 64$ pikseli dla obrazu $512\times 512$ (Pizer i in., 1987; Reza, 2004). Aby wyeliminować sztuczne granice (efekt blokowy – *blocking effect*) na styku sąsiednich regionów, jasność wynikowa każdego piksela jest obliczana jako kombinacja liniowa (interpolacja biliniowa) mapowań z czterech najbliższych środków regionów (Pizer i in., 1983, 1987).  
2. **Ograniczenie wzmocnienia kontrastu (*Contrast Limiting*):** W obszarach o jednorodnej jasności (np. tło medyczne lub niebo) lokalny histogram skupia się w bardzo wąskim zakresie poziomów szarości. Klasyczne wyrównanie takiego histogramu generuje funkcję transformacji o bardzo dużym nachyleniu (*high slope*), co skutkuje drastycznym wzmocnieniem szumu (dwa niemal identyczne piksele zostają rozrzucone na odległe poziomy jasności). CLAHE rozwiązuje ten problem poprzez wprowadzenie progu odcięcia (*clip limit* $\beta$), powyżej którego słupki histogramu są ścinane, a nadmiar pikseli (*excess*) jest równomiernie redystrybuowany pomiędzy wszystkie poziomy szarości (Zuiderveld, 1994; Reza, 2004).

---

## 2\. Tradycyjna implementacja algorytmu CLAHE

Klasyczna realizacja programowa algorytmu CLAHE (Zuiderveld, 1994; Reza, 2004\) przebiega sekwencyjnie w czterech głównych krokach.

### Krok 1: Obliczenie histogramów regionalnych i wyznaczenie progu $\beta$

Obraz dzielony jest na niepokrywające się regiony o rozmiarze $M$ pikseli każdy (np. $M=64\times 64=4096$), zawierające $N$ możliwych poziomów szarości (dla obrazu 8-bitowego $N=256$). Dla każdego regionu $(i,j)$ zliczany jest lokalny histogram ${h}_{i,j}(n)$ dla $n = 0, 1, \dots, N-1$.

Nachylenie funkcji mapującej (dystrybuanty) jest bezpośrednio powiązane z wysokością słupków histogramu. Aby ograniczyć maksymalne nachylenie transformacji do wartości ${s}_{\max\limits_{}}$ (w obrazowaniu medycznym RTG przyjmuje się zazwyczaj ${s}_{\max\limits_{}}=4$), wyznacza się próg odcięcia $\beta$ (*clip limit*) uzależniony od procentowego współczynnika przycięcia $\alpha \in [0,100]$ (Reza, 2004):

$$\beta =\frac{M}{N}\left({1+\frac{\alpha }{100}({s}_{\max\limits_{}}-1)}\right)$$

Dla $\alpha =0$ próg wynosi dokładnie $\beta =\frac{M}{N}$, co wymusza płaski histogram i daje przekształcenie jednostkowe (brak zmian w obrazie). Dla $\alpha =100$ maksymalne dopuszczalne wzmocnienie kontrastu osiąga wartość $\beta ={s}_{\max\limits_{}}\cdot \frac{M}{N}$ (Reza, 2004). W bibliotekach wysokiego poziomu (np. OpenCV) użytkownik podaje zazwyczaj znormalizowany parametr `clipLimit` (domyślnie np. $40.0$ lub $2.0$ w zależności od konwencji skalowania przez $M/N$).

### Krok 2: Przycięcie histogramu i iteracyjna redystrybucja nadmiaru

W klasycznym ujęciu (Zuiderveld, 1994; Reza, 2004 – *Algorithm 1*) proces modyfikacji histogramu składa się z trzech faz:

1. **Zliczenie nadmiaru (*Excess*):** Przejście po wszystkich $N$ przedziałach histogramu. Dla każdego przedziału, w którym $h(n)>\beta$, nadwyżka $h(n)-\beta$ dodawana jest do akumulatora $\text{Excess}$, a sam słupek zostaje przycięty: $h(n)\leftarrow \beta$.
2. **Podział całkowity:** Wyznaczenie średniego przyrostu $m = \lfloor \text{Excess} / N \rfloor$. W kolejnej pętli po wszystkich przedziałach:
   * jeśli $h(n)<\beta -m$, do koszyka dodawana jest wartość $m$, a $\text{Excess}$ pomniejszany jest o $m$;
   * jeśli $\beta -m\leq h(n)<\beta$, koszyk dopełniany jest do pełnego limitu $\beta$, a $\text{Excess}$ pomniejszany jest o faktycznie dodaną różnicę $\beta -h(n)$.
3. **Iteracyjne rozdzielanie reszty (`While Excess > 0`):** Ponieważ niektóre przedziały mogły osiągnąć pułap $\beta$ w poprzednim kroku, w akumulatorze $\text{Excess}$ pozostaje nierozdzielona pula pikseli. Klasyczny algorytm wykonuje pętlę `While`, w której krok po kroku inkrementuje o $1$ wszystkie przedziały spełniające warunek $h(n)<\beta$, aż do całkowitego wyzerowania zmiennej $\text{Excess}$ (Reza, 2004).

### Krok 3: Wyznaczenie dystrybuanty (CDF) i tablic przekodowań (LUT)

Dla każdego zmodyfikowanego histogramu regionalnego ${h}_{i,j}(k)$ wyznaczana jest dyskretna dystrybuanta (CDF), przeskalowana do zakresu poziomów jasności $[0,N-1]$, która pełni rolę lokalnej tablicy przekodowań (*Look-Up Table* – LUT) ${f}_{i,j}(n)$ (Reza, 2004):

$$f_{i,j}(n) = \frac{N - 1}{M} \sum_{k=0}^{n} h_{i,j}(k), \quad n = 0, 1, \dots, N-1$$

### Krok 4: Mapowanie pikseli z podziałem na strefy (IR, BR, CR)

Zgodnie z systematyką przedstawioną przez Rezę (2004), siatka bloków dzieli obraz na trzy odmienne klasy regionów, a każdy region dzieli się dodatkowo na 4 ćwiartki (*quadrants*) względem swojego geometrycznego środka:

* **Regiony wewnętrzne (*Inner Regions* – IR):** Piksele leżące w dowolnej ćwiartce regionu wewnętrznego posiadają 4 otaczające środki sąsiednich bloków. Dla piksela o starej jasności $p_{\text{old}}$, oddalonego w poziomie o $x$ i $y$ od środków kolumn $(i-1,i)$ oraz w pionie o $r$ i $s$ od środków wierszy $(j-1,j)$, nowa wartość $p_{\text{new}}$ wyznaczana jest za pomocą **interpolacji biliniowej** (Reza, 2004): $$p_{\text{new}} = \frac{s}{r+s}\left(\frac{y}{x+y}f_{i-1,j-1}(p_{\text{old}}) + \frac{x}{x+y}f_{i,j-1}(p_{\text{old}})\right) + \frac{r}{r+s}\left(\frac{y}{x+y}f_{i-1,j}(p_{\text{old}}) + \frac{x}{x+y}f_{i,j}(p_{\text{old}})\right)$$
* **Regiony brzegowe (*Border Regions* – BR):** Regiony leżące przy krawędziach obrazu (z wyłączeniem narożników). Ich dwie ćwiartki wewnętrzne podlegają standardowej interpolacji biliniowej (jak w IR), natomiast dwie ćwiartki zewnętrzne (przylegające do granicy obrazu) są mapowane za pomocą **interpolacji liniowej** wyłącznie z dwóch najbliższych środków regionów, np. dla prawej krawędzi (Reza, 2004): $$p_{\text{new}} = \frac{s}{r+s}f_{i,j-1}(p_{\text{old}}) + \frac{r}{r+s}f_{i,j}(p_{\text{old}})$$
* **Regiony narożne (*Corner Regions* – CR):** Cztery skrajne bloki w rogach obrazu. Ćwiartka skierowana do wnętrza obrazu korzysta z interpolacji biliniowej (4 sąsiadów), dwie ćwiartki boczne z interpolacji liniowej (2 sąsiadów), natomiast skrajna ćwiartka zewnętrzna (w samym narożniku obrazu) nie posiada sąsiadów zewnętrznych i korzysta bezpośrednio z pojedynczego mapowania swojego własnego regionu (Reza, 2004): $$p_{\text{new}} = f_{i,j}(p_{\text{old}})$$

---

## 3\. Ulepszenia algorytmiczne i sprzętowe (FPGA / GPU / OpenCL)

Tradycyjna implementacja sekwencyjna CLAHE jest kosztowna obliczeniowo – Reza (2004) oszacował, że przetworzenie pojedynczej klatki $N\times N$ o głębi $n$\-bitowej wymaga około $({2}^{n-9}+{2}^{7})\cdot {N}^{2}$ cykli zegara procesora ogólnego przeznaczenia (ok. 32 milionów cykli dla niewielkiego obrazu 8-bitowego $512\times 512$). W literaturze zaproponowano szereg ulepszeń pozwalających na realizację algorytmu w czasie rzeczywistym.

### 3.1. Optymalizacje matematyczne i potokowe (Reza, 2004\)

W pracy poświęconej realizacji sprzętowej CLAHE w czasie rzeczywistym (układy VLSI/FPGA) Ali M. Reza (2004) wprowadził pięć usprawnień, które bezpośrednio przekładają się również na pisanie wydajnych kerneli OpenCL:

1. **Przycinanie w locie (*On-the-fly clipping* – Algorithm 2):** Zamiast najpierw budować pełny histogram, a potem szukać przekroczeń progu $\beta$, sprawdzenie warunku $h(l)<\beta$ można wykonywać bezpośrednio w momencie zliczania piksela o jasności $l$. Jeśli warunek jest spełniony, inkrementowany jest koszyk $h(l)$, w przeciwnym razie od razu inkrementowany jest licznik nadmiaru $\text{Excess}$.  
2. **Szybka redystrybucja z resztą i ograniczeniem liczby iteracji (Algorithm 3):** Aby uniknąć kosztownej pętli `While` inkrementującej histogram po 1 pikselu, Reza (2004) wprowadził jednoczesną dystrybucję części całkowitej $m = \lfloor \text{Excess} / N \rfloor$ oraz reszty z dzielenia $r = \text{Excess} - m \cdot N$ w jednym przebiegu pętli (dodając $m+1$ do koszyków, dopóki $r>0$). Co kluczowe dla architektur równoległych: **badania symulacyjne autora wykazały, że na rzeczywistych obrazach proces ten zbiega w maksymalnie 3 iteracjach**. Sztywne ograniczenie liczby iteracji redystrybucji do 3 nie powoduje żadnej utraty szczegółów obrazu, a gwarantuje deterministyczny czas wykonania.  
3. **Zastąpienie dzielenia przesunięciem bitowym przy skalowaniu CDF:** Jeżeli wymiary kafelka oraz liczba koszyków są potęgami dwójki (np. blok $64\times 64\Rightarrow M={2}^{12}$ oraz $N={2}^{8}$), współczynnik skalujący dystrybuantę można przybliżyć jako: $$\frac{N-1}{M}=\frac{{2}^{8}-1}{{2}^{12}}={2}^{-4}-{2}^{-12}\approx {2}^{-4}$$  
   &nbsp;Pozwala to zastąpić kosztowne dzielenie zmiennoprzecinkowe pojedynczym przesunięciem bitowym w prawo (`>> 4`).  
4. **Redukcja liczby mnożeń w interpolacji biliniowej z 6 do 3:** Poprzez podstawienie znormalizowanych wag $\eta =\frac{y}{x+y}$ oraz $\mu =\frac{s}{r+s}$, klasyczne równanie interpolacji biliniowej (wymagające 6 mnożeń) można przekształcić do trójstopniowej postaci kaskadowej (Reza, 2004): $$p'_1 = \eta \cdot [f_{i-1,j-1}(p_{\text{old}}) - f_{i,j-1}(p_{\text{old}})] + f_{i,j-1}(p_{\text{old}})$$ $$p'_2 = \eta \cdot [f_{i-1,j}(p_{\text{old}}) - f_{i,j}(p_{\text{old}})] + f_{i,j}(p_{\text{old}})$$ $$p_{\text{new}} = \mu \cdot (p'_1 - p'_2) + p'_2$$ Wymaga to jedynie **3 operacji mnożenia** na piksel (w OpenCL można to zrealizować trzema instrukcjami `fma` / `mad` lub funkcją `mix()`).  
5. **Obsługa niepełnych bloków brzegowych bez dopełniania obrazu (*paddingu*):** Dla obrazów o rozdzielczości niepodzielnej przez rozmiar kafelka (np. niepodzielnej przez 64), Reza (2004) proponuje pozostawienie mniejszych bloków na prawej i dolnej krawędzi obrazu i skorygowanie jedynie współczynnika normalizacji CDF poprzez podzielenie przez rzeczywistą liczbę pikseli $M'$ w danym niepełnym bloku: ${f}_{i,j}(n)=\frac{N-1}{M'}\sum\limits_{k=0}^{n}{h}_{i,j}(k)$.

### 3.2. Optymalizacja obliczania histogramów na GPU (Gómez-Luna i in., 2013\)

Przeniesienie algorytmu CLAHE na procesory graficzne (GPU) napotyka na klasyczny problem zrównoleglania operacji histogramowych. Ponieważ tysiące wątków jednocześnie próbuje zaktualizować niewielką tablicę (256 przedziałów), konieczne jest stosowanie operacji atomowych (`atomicAdd` w CUDA / `atomic_inc` w OpenCL) w szybkiej pamięci współdzielonej (`__shared__` / `__local`).

Jak wykazali Gómez-Luna i in. (2013), w rzeczywistych obrazach występuje silna korelacja przestrzenna – sąsiednie piksele mają bardzo zbliżone lub identyczne wartości jasności (np. gładkie fragmenty skóry, tło). Kiedy kolejne wątki należące do tego samego *warpu* (32 wątki wykonywane w trybie SIMT) odczytują sąsiednie piksele z pamięci globalnej, próbują w tym samym cyklu zaktualizować ten sam adres pamięci lokalnej. Prowadzi to do:

* **Konfliktów pozycji wewnątrz warpu (*intra-warp position conflicts*)** oraz **między warpami (*inter-warp position conflicts*)**, które wymuszają pełną serializację dostępu atomowego (Gómez-Luna i in., 2013).

W celu wyeliminowania tych wąskich gardeł autorzy opracowali podejście **R-per-block** (zbadane na bazie ponad 5000 obrazów naturalnych z baz Van Haterena oraz McGilla), które przewyższa wcześniejsze metody typu *1-per-thread* oraz *1-per-warp* (Podlozhnyuk, 2007; Shams i Kennedy, 2007; Nugteren i in., 2011\) od **1,4 do 15,7 razy** (Gómez-Luna i in., 2013). Podejście to opiera się na trzech filarach:

1. **Replikacja histogramów w pamięci lokalnej (*Replication*):** Zamiast jednego histogramu na grupę roboczą (*block* / *work-group*), w pamięci lokalnej alokowanych jest $R$ prywatnych pod-histogramów (*sub-histograms*). Kolejne wątki w bloku głosują w różnych pod-histogramach zgodnie z resztą z dzielenia swojego identyfikatora: $\text{mod}(\text{ThId}, R)$. Dzięki temu sąsiednie wątki czytające identyczne piksele trafiają do różnych obszarów pamięci. Przy $R=32$ konflikty pozycji wewnątrz 32-wątkowego warpu zostają całkowicie wyeliminowane, a narzut czasowy końcowej redukcji (zsumowania $R$ pod-histogramów w jeden) jest pomijalny (Gómez-Luna i in., 2013).  
2. **Dopełnianie pamięci eliminujące konflikty banków (*Padding*):** Pamięć lokalna GPU podzielona jest na 32 równoległe moduły (banki pamięci), gdzie kolejne 32-bitowe słowa trafiają do kolejnych banków: $\text{mod}(A, 32)$. Ponieważ standardowy rozmiar histogramu ($256$ koszyków) jest wielokrotnością $32$, koszyk o indeksie $d$ w każdym z $R$ pod-histogramów leży dokładnie w tym samym banku pamięci. Sama replikacja zamienia więc konflikty pozycji na **konflikty banków pamięci** (*bank conflicts*), które również serializują dostęp. Rozwiązaniem jest dodanie jednego nieużywanego słowa (*padding* $+1$) na końcu każdego pod-histogramu:

```c
__local int Hs[(BINS + 1) * R]; // np. (256 + 1) * R
```

   Przesuwa to adresację każdego kolejnego pod-histogramu o jeden bank i umożliwia w pełni równoległy zapis przez wątki tego samego warpu (Gómez-Luna i in., 2013). Maksymalny współczynnik replikacji $R$, który nie zmniejsza obłożenia (*occupancy*) multiprocesora SM/CU, wyraża się wzorem: $$R = \left\lfloor \frac{\text{ShMem}_{\text{size}}}{B_{\text{SM}} \cdot (\text{Histogram}_{\text{size}} + 1)} \right\rfloor$$ gdzie $\text{ShMem}_{\text{size}}$ to dostępna pamięć lokalna w słowach 4-bajtowych, a $B_{\text{SM}}$ to liczba grup roboczych przypadających na jeden multiprocesor (Gómez-Luna i in., 2013).

3. **Przeplatany odczyt danych wejściowych (*Interleaved read access*):** Aby zredukować konflikty pomiędzy różnymi warpami tej samej grupy roboczej (*inter-warp conflicts*), kolejne warpy w obrębie grupy nie powinny czytać bezpośrednio sąsiadujących ze sobą fragmentów obrazu. Obraz (lub kafelek w CLAHE) dzielony jest na tyle części, ile warpów zawiera grupa robocza – dzięki temu różne warpy przetwarzają odległe od siebie geometrycznie fragmenty obrazu (o potencjalnie różnej jasności), zachowując jednocześnie ciągłość adresów wewnątrz pojedynczego 32-wątkowego warpu w celu spełnienia wymogu koalescencji pamięci globalnej (Gómez-Luna i in., 2013).

---

## 4\. Bibliografia

1. **Gómez-Luna, J., González-Linares, J. M., Benavides, J. I., & Guil, N. (2013).** *An optimized approach to histogram computation on GPU.* Machine Vision and Applications, 24(5), 899–908. DOI: `10.1007/s00138-012-0443-3`.  
2. **Pizer, S. M., Amburn, E. P., Austin, J. D., Cromartie, R., Geselowitz, A., Greer, T., ter Haar Romeny, B. M., Zimmerman, J. B., & Zuiderveld, K. (1987).** *Adaptive Histogram Equalization and its Variations.* Computer Vision, Graphics, and Image Processing, 39(3), 355–368. DOI: `10.1016/S0734-189X(87)80186-X`.  
3. **Zuiderveld, K. (1994).** *Contrast Limited Adaptive Histogram Equalization.* W: *Graphics Gems IV*, P. S. Heckbert (red.), Academic Press, Cambridge, MA, s. 474–485. DOI: `10.1016/B978-0-12-336156-1.50061-6`.