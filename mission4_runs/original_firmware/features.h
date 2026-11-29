// features.h -- the board's feature pipeline (Module 2), FAST version (Mission 3)
//   frame -> Hann (symmetric, numpy.hanning) -> zero-pad to nfft -> |FFT|^2 / nfft
//   -> HTK mel triangles, 20 Hz .. fs/2 -> 10*log10(max(m,1e-10)) -> optional DCT-II (ortho)
// Same maths as the starter. Speed-ups:
//   1. twiddle table: cos/sin computed ONCE in begin(), not 246,720 times per frame
//   2. radix-2 FFT (N/2 * log2 N butterflies) instead of the textbook O(N^2) DFT
//   3. mel step only visits the bins where each triangle is non-zero
#pragma once
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

struct FeatCfg {
  int fs = 16000, win = 480, hop = 320, nfft = 512, mels = 40, mfcc = 0;
};

class FeaturePipeline {
 public:
  FeatCfg c;
  bool ok = false;

  bool begin(const FeatCfg &cfg) {
    end();
    c = cfg;
    if (c.nfft < 16 || c.nfft > 2048 || (c.nfft & (c.nfft - 1)) || c.win > c.nfft || c.win < 2 ||
        c.hop < 1 || c.mels < 1 || c.mels > 128 || c.mfcc < 0 || c.mfcc > c.mels) return false;
    nb = c.nfft / 2 + 1;
    window = alloc(c.win); re = alloc(c.nfft); im = alloc(c.nfft); pw = alloc(nb);
    melw = alloc((size_t)c.mels * nb); melv = alloc(c.mels);
    twr = alloc(c.nfft / 2); twi = alloc(c.nfft / 2);
    rev = (uint16_t *)malloc(sizeof(uint16_t) * c.nfft);
    melLo = (int *)malloc(sizeof(int) * c.mels); melHi = (int *)malloc(sizeof(int) * c.mels);
    if (c.mfcc) dct = alloc((size_t)c.mfcc * c.mels);
    if (!window || !re || !im || !pw || !melw || !melv || !twr || !twi || !rev || !melLo || !melHi ||
        (c.mfcc && !dct)) { end(); return false; }

    for (int n = 0; n < c.win; n++) window[n] = 0.5f - 0.5f * cosf(2.0f * (float)M_PI * n / (c.win - 1));

    // 1. twiddle table: W^k = cos(2*pi*k/N) - j*sin(2*pi*k/N), k = 0 .. N/2-1 (computed in double, once)
    for (int k = 0; k < c.nfft / 2; k++) {
      double a = 2.0 * M_PI * k / c.nfft;
      twr[k] = (float)cos(a); twi[k] = (float)-sin(a);
    }
    // bit-reversal table for the radix-2 FFT
    int bits = 0; while ((1 << bits) < c.nfft) bits++;
    for (int i = 0; i < c.nfft; i++) {
      int r = 0; for (int b = 0; b < bits; b++) if (i & (1 << b)) r |= 1 << (bits - 1 - b);
      rev[i] = (uint16_t)r;
    }

    // HTK mel filterbank (identical to the starter) + the first/last non-zero bin of each band
    auto hz2mel = [](double f) { return 2595.0 * log10(1.0 + f / 700.0); };
    auto mel2hz = [](double m) { return 700.0 * (pow(10.0, m / 2595.0) - 1.0); };
    double m0 = hz2mel(20.0), m1 = hz2mel(c.fs / 2.0);
    double *edge = (double *)malloc(sizeof(double) * (c.mels + 2));
    for (int i = 0; i < c.mels + 2; i++) edge[i] = mel2hz(m0 + (m1 - m0) * i / (c.mels + 1));
    for (int m = 0; m < c.mels; m++) {
      melLo[m] = nb; melHi[m] = -1;
      for (int k = 0; k < nb; k++) {
        double f = (double)k * c.fs / c.nfft, lo = edge[m], ce = edge[m + 1], hi = edge[m + 2], w = 0;
        if (f > lo && f <= ce) w = (f - lo) / (ce - lo);
        else if (f > ce && f < hi) w = (hi - f) / (hi - ce);
        melw[(size_t)m * nb + k] = (float)w;
        if (w > 0) { if (k < melLo[m]) melLo[m] = k; melHi[m] = k; }
      }
    }
    free(edge);
    for (int q = 0; q < c.mfcc; q++)
      for (int m = 0; m < c.mels; m++)
        dct[(size_t)q * c.mels + m] = (float)((q == 0 ? sqrt(1.0 / c.mels) : sqrt(2.0 / c.mels)) *
                                              cos(M_PI * q * (2 * m + 1) / (2.0 * c.mels)));
    ok = true;
    return true;
  }

  int outSize() const { return c.mfcc ? c.mfcc : c.mels; }

  // frame: c.win float samples (already dequantised). out: outSize() floats.
  void compute(const float *frame, float *out) {
    for (int n = 0; n < c.win; n++) { re[n] = frame[n] * window[n]; im[n] = 0; }
    for (int n = c.win; n < c.nfft; n++) { re[n] = 0; im[n] = 0; }
    fft();
    for (int k = 0; k < nb; k++) pw[k] = (re[k] * re[k] + im[k] * im[k]) / c.nfft;
    for (int m = 0; m < c.mels; m++) {
      const float *w = melw + (size_t)m * nb; float s = 0;
      for (int k = melLo[m]; k <= melHi[m]; k++) s += w[k] * pw[k];   // 3. only the non-zero bins
      melv[m] = 10.0f * log10f(s > 1e-10f ? s : 1e-10f);
    }
    if (!c.mfcc) { memcpy(out, melv, sizeof(float) * c.mels); return; }
    for (int q = 0; q < c.mfcc; q++) {
      const float *d = dct + (size_t)q * c.mels; float s = 0;
      for (int m = 0; m < c.mels; m++) s += d[m] * melv[m];
      out[q] = s;
    }
  }

  void end() {
    float **ps[] = {&window, &re, &im, &pw, &melw, &melv, &dct, &twr, &twi};
    for (auto p : ps) { free(*p); *p = nullptr; }
    free(rev); rev = nullptr; free(melLo); melLo = nullptr; free(melHi); melHi = nullptr;
    ok = false;
  }
  ~FeaturePipeline() { end(); }

 private:
  int nb = 0;
  float *window = nullptr, *re = nullptr, *im = nullptr, *pw = nullptr, *melw = nullptr,
        *melv = nullptr, *dct = nullptr, *twr = nullptr, *twi = nullptr;
  uint16_t *rev = nullptr;
  int *melLo = nullptr, *melHi = nullptr;

  static float *alloc(size_t n) { return (float *)malloc(sizeof(float) * n); }

  // 2. iterative radix-2 FFT, in place on re[]/im[]
  void fft() {
    const int N = c.nfft;
    for (int i = 0; i < N; i++) {                       // reorder into bit-reversed order
      int j = rev[i];
      if (i < j) { float t = re[i]; re[i] = re[j]; re[j] = t; t = im[i]; im[i] = im[j]; im[j] = t; }
    }
    for (int len = 2; len <= N; len <<= 1) {            // log2(N) stages
      int half = len >> 1, step = N / len;
      for (int i = 0; i < N; i += len) {
        for (int j = 0; j < half; j++) {                // butterfly
          float wr = twr[j * step], wi = twi[j * step];   // table look-up, no cosf/sinf
          int a = i + j, b = a + half;
          float vr = re[b] * wr - im[b] * wi;
          float vi = re[b] * wi + im[b] * wr;
          re[b] = re[a] - vr; im[b] = im[a] - vi;
          re[a] += vr;        im[a] += vi;
        }
      }
    }
  }
};