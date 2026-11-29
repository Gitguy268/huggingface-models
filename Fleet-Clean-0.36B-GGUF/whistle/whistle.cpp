// whistle-cli: run Fleet-2 (Cactus Whistle architecture) from a whistle-fleet2-*.gguf file.
//
//   whistle-cli -m whistle-fleet2-F16.gguf -f clip.wav [-l en] [--json] [-t threads]
//
// A line-by-line C++ port of Cactus' open JAX model (cactus-compute @ ee2ffc67: cactus/model/whistle.py and
// cactus/model/architecture.py), float32 throughout, greedy decoding exactly as whistle_finetune._score_quantised:
// position 0 picks a language tag (or uses -l), later positions pick text tokens until EOS.
// It matches that open reference, not Cactus' closed native engine, which scores about 3 WER points better on the
// same weights (see the model card).
//
// Self-contained: its own GGUF reader (F32 / F16 / Q8_0 / I32 tensors), no ggml needed. Matrix products use
// Accelerate on macOS, CBLAS when built with -DWHISTLE_CBLAS, plain loops otherwise.
//
// License: Apache-2.0 (port of Apache-2.0 Cactus code; see NOTICE).

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <stdexcept>
#include <string>
#include <vector>

#if defined(__APPLE__) && !defined(WHISTLE_NO_BLAS)
#include <Accelerate/Accelerate.h>
#define WHISTLE_HAVE_BLAS 1
#elif defined(WHISTLE_CBLAS)
#include <cblas.h>
#define WHISTLE_HAVE_BLAS 1
#endif

using std::string;
using std::vector;
typedef vector<float> Vec;

// ------------------------------------------------------------------------------------------------------- GGUF
struct Tensor {
    vector<int64_t> shape;  // numpy order (outermost first)
    Vec f;                  // dequantised float data (row-major)
    vector<int32_t> i;      // for I32 tensors
    size_t numel() const { size_t n = 1; for (auto s : shape) n *= (size_t)s; return n; }
};

struct KV {
    int type = -1;
    uint64_t u = 0; double d = 0; bool b = false; string s;
    vector<string> sa; vector<double> na;
};

static float f16_to_f32(uint16_t h) {
    uint32_t sign = (uint32_t)(h & 0x8000) << 16, exp = (h >> 10) & 0x1f, mant = h & 0x3ff, bits;
    if (exp == 0) {
        if (mant == 0) bits = sign;
        else { exp = 1; while (!(mant & 0x400)) { mant <<= 1; exp--; } mant &= 0x3ff; bits = sign | ((exp + 112) << 23) | (mant << 13); }
    } else if (exp == 31) bits = sign | 0x7f800000 | (mant << 13);
    else bits = sign | ((exp + 112) << 23) | (mant << 13);
    float f; memcpy(&f, &bits, 4); return f;
}

struct GGUF {
    std::map<string, KV> kv;
    std::map<string, Tensor> t;

    static uint64_t rd_u64(std::ifstream &in) { uint64_t v; in.read((char *)&v, 8); return v; }
    static uint32_t rd_u32(std::ifstream &in) { uint32_t v; in.read((char *)&v, 4); return v; }
    static string rd_str(std::ifstream &in) { uint64_t n = rd_u64(in); string s(n, '\0'); in.read(&s[0], n); return s; }

    static void rd_val(std::ifstream &in, int type, KV &v) {
        switch (type) {
            case 0: { uint8_t x; in.read((char *)&x, 1); v.u = x; v.d = x; break; }
            case 1: { int8_t x; in.read((char *)&x, 1); v.d = x; v.u = (uint64_t)x; break; }
            case 2: { uint16_t x; in.read((char *)&x, 2); v.u = x; v.d = x; break; }
            case 3: { int16_t x; in.read((char *)&x, 2); v.d = x; v.u = (uint64_t)x; break; }
            case 4: { uint32_t x; in.read((char *)&x, 4); v.u = x; v.d = x; break; }
            case 5: { int32_t x; in.read((char *)&x, 4); v.d = x; v.u = (uint64_t)x; break; }
            case 6: { float x; in.read((char *)&x, 4); v.d = x; break; }
            case 7: { uint8_t x; in.read((char *)&x, 1); v.b = x != 0; v.u = x; break; }
            case 8: v.s = rd_str(in); break;
            case 10: { uint64_t x; in.read((char *)&x, 8); v.u = x; v.d = (double)x; break; }
            case 11: { int64_t x; in.read((char *)&x, 8); v.d = (double)x; v.u = (uint64_t)x; break; }
            case 12: { double x; in.read((char *)&x, 8); v.d = x; break; }
            case 9: {
                int et = (int)rd_u32(in); uint64_t n = rd_u64(in);
                for (uint64_t k = 0; k < n; k++) {
                    KV e; rd_val(in, et, e);
                    if (et == 8) v.sa.push_back(e.s); else v.na.push_back(et == 6 || et == 12 ? e.d : (double)(int64_t)e.u);
                }
                break;
            }
            default: throw std::runtime_error("gguf: unknown kv type " + std::to_string(type));
        }
    }

    void load(const string &path) {
        std::ifstream in(path, std::ios::binary);
        if (!in) throw std::runtime_error("cannot open " + path);
        char magic[4]; in.read(magic, 4);
        if (memcmp(magic, "GGUF", 4) != 0) throw std::runtime_error(path + " is not a GGUF file");
        uint32_t version = rd_u32(in);
        if (version < 2) throw std::runtime_error("gguf version too old");
        uint64_t n_t = rd_u64(in), n_kv = rd_u64(in);
        for (uint64_t k = 0; k < n_kv; k++) {
            string key = rd_str(in); KV v; v.type = (int)rd_u32(in); rd_val(in, v.type, v); kv[key] = v;
        }
        struct Info { string name; vector<int64_t> ne; uint32_t type; uint64_t off; };
        vector<Info> infos;
        for (uint64_t k = 0; k < n_t; k++) {
            Info inf; inf.name = rd_str(in); uint32_t nd = rd_u32(in);
            for (uint32_t d = 0; d < nd; d++) inf.ne.push_back((int64_t)rd_u64(in));
            inf.type = rd_u32(in); inf.off = rd_u64(in); infos.push_back(inf);
        }
        uint64_t align = kv.count("general.alignment") ? kv["general.alignment"].u : 32;
        uint64_t pos = (uint64_t)in.tellg(), base = (pos + align - 1) / align * align;
        for (auto &inf : infos) {
            Tensor T; size_t n = 1;
            for (auto it = inf.ne.rbegin(); it != inf.ne.rend(); ++it) { T.shape.push_back(*it); n *= (size_t)*it; }
            in.seekg((std::streamoff)(base + inf.off));
            if (inf.type == 0) { T.f.resize(n); in.read((char *)T.f.data(), n * 4); }
            else if (inf.type == 1) {
                vector<uint16_t> h(n); in.read((char *)h.data(), n * 2); T.f.resize(n);
                for (size_t q = 0; q < n; q++) T.f[q] = f16_to_f32(h[q]);
            } else if (inf.type == 8) {  // Q8_0: blocks of 32 = f16 scale + 32 int8
                size_t nb = n / 32; vector<uint8_t> raw(nb * 34); in.read((char *)raw.data(), raw.size()); T.f.resize(n);
                for (size_t b = 0; b < nb; b++) {
                    uint16_t hs; memcpy(&hs, &raw[b * 34], 2); float d = f16_to_f32(hs);
                    for (int q = 0; q < 32; q++) T.f[b * 32 + q] = d * (float)(int8_t)raw[b * 34 + 2 + q];
                }
            } else if (inf.type == 26) { T.i.resize(n); in.read((char *)T.i.data(), n * 4); }
            else throw std::runtime_error("unsupported tensor type " + std::to_string(inf.type) + " for " + inf.name);
            if (!in) throw std::runtime_error("short read for tensor " + inf.name);
            t[inf.name] = std::move(T);
        }
    }

    const Tensor &get(const string &name) const {
        auto it = t.find(name);
        if (it == t.end()) throw std::runtime_error("missing tensor " + name);
        return it->second;
    }
    const Vec &f(const string &name) const { return get(name).f; }
    uint32_t u(const string &key) const {
        auto it = kv.find(key);
        if (it == kv.end()) throw std::runtime_error("missing key " + key);
        return (uint32_t)it->second.u;
    }
};

// ------------------------------------------------------------------------------------------------------- math
// Y[T x out] = X[T x in] * W[out x in]^T
static void matmul(const float *X, int T, int in, const float *W, int out, float *Y) {
#ifdef WHISTLE_HAVE_BLAS
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, T, out, in, 1.0f, X, in, W, in, 0.0f, Y, out);
#else
    for (int t = 0; t < T; t++)
        for (int o = 0; o < out; o++) {
            const float *x = X + (size_t)t * in, *w = W + (size_t)o * in; float s = 0;
            for (int k = 0; k < in; k++) s += x[k] * w[k];
            Y[(size_t)t * out + o] = s;
        }
#endif
}
static Vec mm(const Vec &X, int T, int in, const Vec &W, int out) {
    Vec Y((size_t)T * out); matmul(X.data(), T, in, W.data(), out, Y.data()); return Y;
}
static inline float sigm(float x) { return 1.0f / (1.0f + std::exp(-x)); }
static inline float silu(float x) { return x * sigm(x); }

// ZCRMSNorm: (1 + scale) * x / sqrt(mean(x^2) + 1e-6), per row of width d
static void zcrms(float *x, int rows, int d, const float *scale) {
    for (int r = 0; r < rows; r++) {
        float *v = x + (size_t)r * d; double ss = 0;
        for (int k = 0; k < d; k++) ss += (double)v[k] * v[k];
        float inv = 1.0f / std::sqrt((float)(ss / d) + 1e-6f);
        for (int k = 0; k < d; k++) v[k] = (1.0f + scale[k]) * v[k] * inv;
    }
}
static Vec zcrms_c(const Vec &x, int rows, int d, const Vec &scale) { Vec y = x; zcrms(y.data(), rows, d, scale.data()); return y; }
static void rms_unit(const float *x, int d, float *out) {
    double ss = 0; for (int k = 0; k < d; k++) ss += (double)x[k] * x[k];
    float inv = 1.0f / std::sqrt((float)(ss / d) + 1e-6f);
    for (int k = 0; k < d; k++) out[k] = x[k] * inv;
}

// rope on one head vector of width hd at position p (rotate-half layout)
static void rope(float *v, int hd, int p, float theta) {
    int half = hd / 2;
    for (int k = 0; k < half; k++) {
        float freq = 1.0f / std::pow(theta, (float)(2 * k) / (float)hd);
        float a = (float)p * freq, c = std::cos(a), s = std::sin(a);
        float x1 = v[k], x2 = v[k + half];
        v[k] = x1 * c - x2 * s; v[k + half] = x2 * c + x1 * s;
    }
}

// Python-compatible UTF-8 repair: each maximal invalid subpart becomes one U+FFFD
static string utf8_replace(const string &in) {
    const string rep = "\xef\xbf\xbd"; string out; size_t i = 0, n = in.size();
    auto b = [&](size_t k) { return (unsigned char)in[k]; };
    while (i < n) {
        unsigned char c = b(i); int need; unsigned char lo = 0x80, hi = 0xBF;
        if (c < 0x80) { out.push_back((char)c); i++; continue; }
        else if (c >= 0xC2 && c <= 0xDF) need = 1;
        else if (c == 0xE0) { need = 2; lo = 0xA0; }
        else if ((c >= 0xE1 && c <= 0xEC) || c == 0xEE || c == 0xEF) need = 2;
        else if (c == 0xED) { need = 2; hi = 0x9F; }
        else if (c == 0xF0) { need = 3; lo = 0x90; }
        else if (c >= 0xF1 && c <= 0xF3) need = 3;
        else if (c == 0xF4) { need = 3; hi = 0x8F; }
        else { out += rep; i++; continue; }
        size_t j = i + 1; int got = 0;
        while (got < need && j < n) {
            unsigned char d = b(j), l = got == 0 ? lo : 0x80, h = got == 0 ? hi : 0xBF;
            if (d < l || d > h) break;
            j++; got++;
        }
        if (got == need) out.append(in, i, j - i); else out += rep;
        i = j;
    }
    return out;
}

// ------------------------------------------------------------------------------------------------------- model
struct Hada { Vec d1, d2, b2, d3, d4, w1a, w1b, w2a, w2b, w3a, w3b, cond_v, cond_u; };

struct Whistle {
    GGUF g;
    int text, dim, kv_heads, qk, vd, heads, enc_layers, dec_layers, conv_k, taps, lanes, enc_lanes, slots, hashes;
    int stem_c, stem_stages, mels, rate, fft, win, hop, max_tokens, pad, eos, bos, vocab, e_taps, e_dil;
    float theta;
    vector<int> sites, orders; vector<string> languages, pieces; vector<int> types;
    bool byte_fallback = true, add_dummy = false;
    vector<int32_t> p1, p2; int ba, bb;

    void load(const string &path) {
        g.load(path);
        auto U = [&](const char *k) { return (int)g.u(string("whistle.") + k); };
        text = U("text"); dim = U("dim"); kv_heads = U("kv_heads"); qk = U("qk_dim"); vd = U("v_dim"); heads = U("heads");
        enc_layers = U("enc_layers"); dec_layers = U("dec_layers"); conv_k = U("conv_kernel"); taps = U("taps");
        lanes = U("lanes"); enc_lanes = U("enc_lanes"); slots = U("slots"); hashes = U("hashes"); stem_c = U("stem");
        stem_stages = U("stem_stages"); mels = U("mels"); rate = U("rate"); fft = U("fft"); win = U("win"); hop = U("hop");
        max_tokens = U("max_tokens"); pad = U("pad"); eos = U("eos"); bos = U("bos"); vocab = U("vocab");
        e_taps = U("engram_taps"); e_dil = U("engram_dilation");
        theta = (float)g.kv["whistle.rope_theta"].d;
        for (double v : g.kv["whistle.sites"].na) sites.push_back((int)v);
        for (double v : g.kv["whistle.orders"].na) orders.push_back((int)v);
        languages = g.kv["whistle.languages"].sa;
        pieces = g.kv["tokenizer.ggml.tokens"].sa;
        for (double v : g.kv["tokenizer.ggml.token_type"].na) types.push_back((int)v);
        if (g.kv.count("tokenizer.ggml.byte_fallback")) byte_fallback = g.kv["tokenizer.ggml.byte_fallback"].b;
        if (g.kv.count("tokenizer.ggml.add_dummy_prefix")) add_dummy = g.kv["tokenizer.ggml.add_dummy_prefix"].b;
        p1 = g.get("hada.p1").i; p2 = g.get("hada.p2").i;
        int n = 1; while (n < dim) n <<= 1;
        if (n != dim) throw std::runtime_error("only power-of-two model widths are supported");
        int bits = 0; while ((1 << bits) < n) bits++;  // (n-1).bit_length() for powers of two
        ba = 1 << (bits / 2); bb = n / ba;
        if ((int)pieces.size() != vocab) throw std::runtime_error("tokenizer size != vocab");
    }

    Hada hada(const string &p) const {
        Hada h; h.d1 = g.f(p + ".d1"); h.d2 = g.f(p + ".d2"); h.b2 = g.f(p + ".b2"); h.d3 = g.f(p + ".d3"); h.d4 = g.f(p + ".d4");
        h.w1a = g.f(p + ".w1a"); h.w1b = g.f(p + ".w1b"); h.w2a = g.f(p + ".w2a"); h.w2b = g.f(p + ".w2b");
        h.w3a = g.f(p + ".w3a"); h.w3b = g.f(p + ".w3b"); h.cond_v = g.f(p + ".cond_v"); h.cond_u = g.f(p + ".cond_u");
        return h;
    }

    // out = A^T Z B for Z (ba x bb) stored row-major in z (one row of width n)
    void kron(const float *z, const Vec &A, const Vec &B, float *out) const {
        vector<float> zb((size_t)ba * bb, 0.0f);  // Z B
        for (int i = 0; i < ba; i++)
            for (int j = 0; j < bb; j++) {
                float zij = z[i * bb + j]; if (zij == 0.0f) continue;
                const float *brow = &B[(size_t)j * bb]; float *dst = &zb[(size_t)i * bb];
                for (int l = 0; l < bb; l++) dst[l] += zij * brow[l];
            }
        for (int k = 0; k < ba * bb; k++) out[k] = 0.0f;
        for (int i = 0; i < ba; i++)
            for (int k = 0; k < ba; k++) {
                float a = A[(size_t)i * ba + k]; const float *src = &zb[(size_t)i * bb]; float *dst = out + (size_t)k * bb;
                for (int l = 0; l < bb; l++) dst[l] += a * src[l];
            }
    }

    // HadamardMLP on rows x (rows x dim) -> returns rows x dim
    Vec hadamard(const Vec &x, int rows, const Hada &h) const {
        const int n = dim, R = (int)h.cond_u.size() / n;
        Vec out((size_t)rows * n), z(n), t(n), cond(n), sm(R);
        for (int r = 0; r < rows; r++) {
            const float *xr = &x[(size_t)r * n];
            // cond = 1 + softmax(x @ cond_v) @ cond_u
            float mx = -INFINITY;
            for (int q = 0; q < R; q++) { float s = 0; for (int k = 0; k < n; k++) s += xr[k] * h.cond_v[(size_t)k * R + q]; sm[q] = s; mx = std::max(mx, s); }
            float den = 0; for (int q = 0; q < R; q++) { sm[q] = std::exp(sm[q] - mx); den += sm[q]; }
            for (int q = 0; q < R; q++) sm[q] /= den;
            for (int k = 0; k < n; k++) { float s = 0; for (int q = 0; q < R; q++) s += sm[q] * h.cond_u[(size_t)q * n + k]; cond[k] = 1.0f + s; }
            for (int k = 0; k < n; k++) z[k] = h.d1[k] * xr[k];
            kron(z.data(), h.w1a, h.w1b, t.data());
            for (int k = 0; k < n; k++) z[k] = t[p1[k]];
            for (int k = 0; k < n; k++) z[k] = silu(h.d2[k] * cond[k] * z[k] + h.b2[k]);
            kron(z.data(), h.w2a, h.w2b, t.data());
            for (int k = 0; k < n; k++) z[k] = t[p2[k]];
            for (int k = 0; k < n; k++) z[k] = h.d3[k] * z[k];
            kron(z.data(), h.w3a, h.w3b, t.data());
            float *o = &out[(size_t)r * n];
            for (int k = 0; k < n; k++) o[k] = h.d4[k] * t[k];
        }
        return out;
    }

    // ---------------------------------------------------------------------------------------------- features
    static void fft_inplace(vector<double> &re, vector<double> &im) {
        size_t n = re.size();
        for (size_t i = 1, j = 0; i < n; i++) {
            size_t bit = n >> 1; for (; j & bit; bit >>= 1) j ^= bit; j ^= bit;
            if (i < j) { std::swap(re[i], re[j]); std::swap(im[i], im[j]); }
        }
        for (size_t len = 2; len <= n; len <<= 1) {
            double ang = -2 * M_PI / (double)len, wr = std::cos(ang), wi = std::sin(ang);
            for (size_t i = 0; i < n; i += len) {
                double cr = 1, ci = 0;
                for (size_t j = 0; j < len / 2; j++) {
                    double ur = re[i + j], ui = im[i + j];
                    double vr = re[i + j + len / 2] * cr - im[i + j + len / 2] * ci;
                    double vi = re[i + j + len / 2] * ci + im[i + j + len / 2] * cr;
                    re[i + j] = ur + vr; im[i + j] = ui + vi; re[i + j + len / 2] = ur - vr; im[i + j + len / 2] = ui - vi;
                    double nr = cr * wr - ci * wi; ci = cr * wi + ci * wr; cr = nr;
                }
            }
        }
    }

    // log-mel features, normalised per clip: returns frames x mels; n_valid = samples / hop
    Vec features(const Vec &wav, int &frames, int &n_valid) const {
        const int L = (int)wav.size(), half = win / 2, nb = fft / 2 + 1;
        frames = L / hop + 1; n_valid = L / hop;
        vector<double> w(win);
        for (int k = 0; k < win; k++) w[k] = 0.5 - 0.5 * std::cos(2.0 * M_PI * k / (double)(win - 1));  // np.hanning
        const Vec &mel = g.f("mel");  // nb x mels
        Vec x((size_t)frames * mels);
        vector<double> re(fft), im(fft), power(nb);
        for (int f = 0; f < frames; f++) {
            std::fill(re.begin(), re.end(), 0.0); std::fill(im.begin(), im.end(), 0.0);
            for (int k = 0; k < win; k++) {
                int s = f * hop + k - half;  // zero boundary padding of win/2 on both sides
                re[k] = (s >= 0 && s < L) ? (double)wav[s] * w[k] : 0.0;
            }
            fft_inplace(re, im);
            for (int k = 0; k < nb; k++) power[k] = re[k] * re[k] + im[k] * im[k];
            for (int m = 0; m < mels; m++) {
                double s = 0; for (int k = 0; k < nb; k++) s += power[k] * mel[(size_t)k * mels + m];
                x[(size_t)f * mels + m] = (float)std::log(s + std::pow(2.0, -24));
            }
        }
        int nv = std::max(n_valid, 1);
        for (int m = 0; m < mels; m++) {
            double mean = 0; for (int f = 0; f < n_valid; f++) mean += x[(size_t)f * mels + m];
            mean /= nv;
            double var = 0; for (int f = 0; f < n_valid; f++) { double d = x[(size_t)f * mels + m] - mean; var += d * d; }
            double sd = std::sqrt(var / std::max(n_valid - 1, 1));
            for (int f = 0; f < frames; f++)
                x[(size_t)f * mels + m] = f < n_valid ? (float)((x[(size_t)f * mels + m] - mean) / (sd + 1e-5)) : 0.0f;
        }
        return x;
    }

    // ---------------------------------------------------------------------------------------------- stem
    // input x: T x W x C (row-major), 3x3 stride-2 pad-1 conv; depthwise when C == stem_c, broadcast when C == 1
    static Vec down(const Vec &x, int T, int W, int C, const Vec &w, int Cout, int &To, int &Wo) {
        To = (T - 1) / 2 + 1; Wo = (W - 1) / 2 + 1;
        Vec y((size_t)To * Wo * Cout, 0.0f);
        for (int t = 0; t < To; t++)
            for (int f = 0; f < Wo; f++)
                for (int kh = 0; kh < 3; kh++) {
                    int ti = 2 * t + kh - 1; if (ti < 0 || ti >= T) continue;
                    for (int kw = 0; kw < 3; kw++) {
                        int fi = 2 * f + kw - 1; if (fi < 0 || fi >= W) continue;
                        const float *src = &x[((size_t)ti * W + fi) * C]; const float *kk = &w[(size_t)(kh * 3 + kw) * Cout];
                        float *dst = &y[((size_t)t * Wo + f) * Cout];
                        for (int c = 0; c < Cout; c++) dst[c] += src[C == 1 ? 0 : c] * kk[c];
                    }
                }
        return y;
    }

    Vec stem(const Vec &feat, int frames, int n_valid, int &T, int &len) const {
        int W = mels, To, Wo; len = n_valid;
        Vec x = down(feat, frames, W, 1, g.f("stem.w"), stem_c, To, Wo);
        T = To; W = Wo; len = (len + 1) / 2;
        auto mask = [&](Vec &v) { for (size_t q = (size_t)len * W * stem_c; q < v.size(); q++) v[q] = 0.0f; };
        mask(x);
        for (int i = 1; i < stem_stages; i++) {
            for (auto &v : x) v = silu(v);
            x = down(x, T, W, stem_c, g.f("stem.dw_" + std::to_string(i)), stem_c, To, Wo);
            T = To; W = Wo; len = (len + 1) / 2; mask(x);
            x = mm(x, T * W, stem_c, g.f("stem.pw_" + std::to_string(i)), stem_c);
        }
        for (auto &v : x) v = silu(v);
        Vec flat((size_t)T * stem_c * W);  // swap (W, C) -> (C, W), then flatten
        for (int t = 0; t < T; t++)
            for (int f = 0; f < W; f++)
                for (int c = 0; c < stem_c; c++) flat[((size_t)t * stem_c + c) * W + f] = x[((size_t)t * W + f) * stem_c + c];
        return mm(flat, T, stem_c * W, g.f("stem.out"), dim);
    }

    // ---------------------------------------------------------------------------------------------- lanes (mHC)
    struct Mix { Vec hpre, hpost, hres; };  // per row: n, n, n*n
    Mix lane_mix(const float *X, int rows, const string &prefix, int l, int L, int n) const {
        const int nC = n * dim;
        Vec nx((size_t)rows * nC);
        for (int r = 0; r < rows; r++) rms_unit(X + (size_t)r * nC, nC, &nx[(size_t)r * nC]);
        string p = prefix + "." + std::to_string(l) + ".mhc.";
        Vec pre = mm(nx, rows, nC, g.f(p + "phi_pre"), n), post = mm(nx, rows, nC, g.f(p + "phi_post"), n),
            res = mm(nx, rows, nC, g.f(p + "phi_res"), n * n);
        const Vec &a_pre = g.f(prefix + ".mhc.a_pre"), &a_post = g.f(prefix + ".mhc.a_post"), &a_res = g.f(prefix + ".mhc.a_res");
        const Vec &b_pre = g.f(prefix + ".mhc.b_pre"), &b_post = g.f(prefix + ".mhc.b_post"), &b_res = g.f(prefix + ".mhc.b_res");
        Mix m; m.hpre.resize((size_t)rows * n); m.hpost.resize((size_t)rows * n); m.hres.resize((size_t)rows * n * n);
        int lane = l % n;
        for (int r = 0; r < rows; r++) {
            for (int i = 0; i < n; i++) {
                float pre_off = i == lane ? 4.0f : -4.0f, post_off = i == lane ? 0.0f : -4.0f;
                m.hpre[(size_t)r * n + i] = sigm(a_pre[l] * pre[(size_t)r * n + i] + b_pre[(size_t)l * n + i] + pre_off);
                m.hpost[(size_t)r * n + i] = 2.0f * sigm(a_post[l] * post[(size_t)r * n + i] + b_post[(size_t)l * n + i] + post_off);
            }
            vector<double> K(n * n);
            for (int q = 0; q < n * n; q++) K[q] = (double)(a_res[l] * res[(size_t)r * n * n + q] + b_res[(size_t)l * n * n + q]);
            for (int it = 0; it < 20; it++) {  // Sinkhorn in log space: rows, then columns
                for (int i = 0; i < n; i++) {
                    double mx = -INFINITY; for (int j = 0; j < n; j++) mx = std::max(mx, K[i * n + j]);
                    double s = 0; for (int j = 0; j < n; j++) s += std::exp(K[i * n + j] - mx);
                    double lse = mx + std::log(s); for (int j = 0; j < n; j++) K[i * n + j] -= lse;
                }
                for (int j = 0; j < n; j++) {
                    double mx = -INFINITY; for (int i = 0; i < n; i++) mx = std::max(mx, K[i * n + j]);
                    double s = 0; for (int i = 0; i < n; i++) s += std::exp(K[i * n + j] - mx);
                    double lse = mx + std::log(s); for (int i = 0; i < n; i++) K[i * n + j] -= lse;
                }
            }
            for (int q = 0; q < n * n; q++) m.hres[(size_t)r * n * n + q] = (float)std::exp(K[q]);
        }
        return m;
    }
    // u = sum_n hpre * X ; X' = hres X + hpost y
    void lane_in(const float *X, const Mix &m, int rows, int n, float *u) const {
        for (int r = 0; r < rows; r++)
            for (int c = 0; c < dim; c++) {
                float s = 0; for (int i = 0; i < n; i++) s += m.hpre[(size_t)r * n + i] * X[((size_t)r * n + i) * dim + c];
                u[(size_t)r * dim + c] = s;
            }
    }
    void lane_out(float *X, const Mix &m, int rows, int n, const float *y) const {
        Vec tmp((size_t)n * dim);
        for (int r = 0; r < rows; r++) {
            float *Xr = X + (size_t)r * n * dim;
            for (int i = 0; i < n; i++)
                for (int c = 0; c < dim; c++) {
                    float s = 0; for (int j = 0; j < n; j++) s += m.hres[((size_t)r * n + i) * n + j] * Xr[(size_t)j * dim + c];
                    tmp[(size_t)i * dim + c] = s + m.hpost[(size_t)r * n + i] * y[(size_t)r * dim + c];
                }
            std::copy(tmp.begin(), tmp.end(), Xr);
        }
    }

    // ---------------------------------------------------------------------------------------------- encoder
    Vec encoder_block(const Vec &u, int T, int len, int l) const {
        string p = "enc." + std::to_string(l);
        Vec x = u, h, y;
        h = hadamard(zcrms_c(x, T, dim, g.f(p + ".pre_hada_norm_0")), T, hada(p + ".hada0"));
        for (size_t q = 0; q < x.size(); q++) x[q] += 0.5f * h[q];
        // self-attention (bidirectional, keys masked past len)
        Vec hn = zcrms_c(x, T, dim, g.f(p + ".ZCRMSNorm_0"));
        Vec q = mm(hn, T, dim, g.f(p + ".attn.q"), heads * qk), k = mm(hn, T, dim, g.f(p + ".attn.k"), kv_heads * qk),
            v = mm(hn, T, dim, g.f(p + ".attn.v"), kv_heads * vd), gate = mm(hn, T, dim, g.f(p + ".attn.gate"), heads * vd);
        zcrms(q.data(), T * heads, qk, g.f(p + ".attn.q_norm").data());
        zcrms(k.data(), T * kv_heads, qk, g.f(p + ".attn.k_norm").data());
        for (int t = 0; t < T; t++) {
            for (int hh = 0; hh < heads; hh++) rope(&q[((size_t)t * heads + hh) * qk], qk, t, theta);
            for (int hh = 0; hh < kv_heads; hh++) rope(&k[((size_t)t * kv_heads + hh) * qk], qk, t, theta);
        }
        Vec att((size_t)T * heads * vd);
        attention(q.data(), T, k.data(), v.data(), len, heads / kv_heads, -1, att.data());
        for (size_t z = 0; z < att.size(); z++) att[z] *= sigm(gate[z]);
        y = mm(att, T, heads * vd, g.f(p + ".attn.out"), dim);
        zcrms(y.data(), T, dim, g.f(p + ".post_attn_norm").data());
        float ag = sigm(g.f(p + ".attn_gate")[0]);
        for (size_t z = 0; z < x.size(); z++) x[z] += ag * y[z];
        // conv module
        hn = zcrms_c(x, T, dim, g.f(p + ".conv_norm"));
        Vec pw = mm(hn, T, dim, g.f(p + ".pw1"), 2 * dim), gl((size_t)T * dim);
        for (int t = 0; t < T; t++)
            for (int c = 0; c < dim; c++)
                gl[(size_t)t * dim + c] = t < len ? pw[(size_t)t * 2 * dim + c] * sigm(pw[(size_t)t * 2 * dim + dim + c]) : 0.0f;
        const Vec &dw = g.f(p + ".dw"); int K = conv_k, P = (conv_k - 1) / 2;
        Vec cv((size_t)T * dim, 0.0f);
        for (int t = 0; t < T; t++)
            for (int kk = 0; kk < K; kk++) {
                int s = t + kk - P; if (s < 0 || s >= T) continue;
                for (int c = 0; c < dim; c++) cv[(size_t)t * dim + c] += gl[(size_t)s * dim + c] * dw[(size_t)kk * dim + c];
            }
        zcrms(cv.data(), T, dim, g.f(p + ".conv_out_norm").data());
        for (auto &z : cv) z = silu(z);
        y = mm(cv, T, dim, g.f(p + ".pw2"), dim);
        for (size_t z = 0; z < x.size(); z++) x[z] += y[z];
        h = hadamard(zcrms_c(x, T, dim, g.f(p + ".pre_hada_norm")), T, hada(p + ".hada1"));
        for (size_t z = 0; z < x.size(); z++) x[z] += 0.5f * h[z];
        return x;
    }

    // softmax attention for Tq query rows over keys [0, n_keys); grouped heads (rep q heads per kv head);
    // causal_pos >= 0 means the single query sits at that position (keys must already be limited)
    void attention(const float *q, int Tq, const float *k, const float *v, int n_keys, int rep, int, float *out) const {
        const int kvh = heads / rep; const float scale = 1.0f / std::sqrt((float)qk);
        vector<float> s(n_keys);
        for (int t = 0; t < Tq; t++)
            for (int hh = 0; hh < heads; hh++) {
                const float *qv = q + ((size_t)t * heads + hh) * qk; int kh = hh / rep; float mx = -INFINITY;
                for (int j = 0; j < n_keys; j++) {
                    const float *kv = k + ((size_t)j * kvh + kh) * qk; float d = 0;
                    for (int z = 0; z < qk; z++) d += qv[z] * kv[z];
                    s[j] = d * scale; mx = std::max(mx, s[j]);
                }
                float den = 0; for (int j = 0; j < n_keys; j++) { s[j] = std::exp(s[j] - mx); den += s[j]; }
                float *o = out + ((size_t)t * heads + hh) * vd;
                for (int z = 0; z < vd; z++) o[z] = 0.0f;
                for (int j = 0; j < n_keys; j++) {
                    const float *vv = v + ((size_t)j * kvh + kh) * vd; float w = s[j] / den;
                    for (int z = 0; z < vd; z++) o[z] += w * vv[z];
                }
            }
    }

    Vec encode(const Vec &wav, int &T, int &len, Vec *dump_feat = nullptr, Vec *dump_stem = nullptr) const {
        int frames, n_valid;
        Vec feat = features(wav, frames, n_valid);
        if (dump_feat) *dump_feat = feat;
        Vec x = stem(feat, frames, n_valid, T, len);
        if (dump_stem) *dump_stem = x;
        if (T % 2) { x.resize((size_t)(T + 1) * dim, 0.0f); T += 1; }
        const int n = enc_lanes;
        Vec X((size_t)T * n * dim);
        for (int t = 0; t < T; t++)
            for (int i = 0; i < n; i++) std::copy(&x[(size_t)t * dim], &x[(size_t)(t + 1) * dim], &X[((size_t)t * n + i) * dim]);
        Vec u((size_t)T * dim);
        for (int l = 0; l < enc_layers; l++) {
            Mix m = lane_mix(X.data(), T, "enc", l, enc_layers, n);
            lane_in(X.data(), m, T, n, u.data());
            Vec y = encoder_block(u, T, len, l);
            for (size_t z = 0; z < y.size(); z++) y[z] -= u[z];
            lane_out(X.data(), m, T, n, y.data());
        }
        Vec out((size_t)T * dim, 0.0f);
        for (int t = 0; t < T; t++)
            for (int c = 0; c < dim; c++) {
                float s = 0; for (int i = 0; i < n; i++) s += X[((size_t)t * n + i) * dim + c];
                out[(size_t)t * dim + c] = s / n;
            }
        zcrms(out.data(), T, dim, g.f("enc.final_norm").data());
        return out;
    }

    // ---------------------------------------------------------------------------------------------- decoder
    struct DecState {
        int pos = 0;
        vector<int> tokens;
        vector<Vec> qraw, kraw, vraw;   // per layer: history of raw projections (pos x width)
        vector<Vec> K, V;               // per layer: keys / values after taps, norm, rope (pos x kv_heads x hd)
        vector<Vec> cK, cV;             // per layer: cross keys / values over memory
        vector<Vec> ev_hist;            // per engram site: value_proj outputs per position
        int mem_len = 0, mem_T = 0;
    };

    void start(DecState &st, const Vec &enc, int T, int len) const {
        st = DecState(); st.mem_len = len; st.mem_T = T;
        Vec mem = enc; float pg = sigm(g.f("pe_gate")[0]); int hd = dim / 2;
        for (int t = 0; t < T; t++)
            for (int k = 0; k < hd; k++) {
                float a = (float)t * std::exp(-std::log(10000.0f) / (float)(hd - 1) * (float)k);
                mem[(size_t)t * dim + k] += pg * std::sin(a); mem[(size_t)t * dim + hd + k] += pg * std::cos(a);
            }
        st.qraw.resize(dec_layers); st.kraw.resize(dec_layers); st.vraw.resize(dec_layers);
        st.K.resize(dec_layers); st.V.resize(dec_layers); st.cK.resize(dec_layers); st.cV.resize(dec_layers);
        st.ev_hist.resize(sites.size());
        for (int l = 0; l < dec_layers; l++) {
            string p = "dec." + std::to_string(l) + ".cross.";
            st.cK[l] = mm(mem, T, dim, g.f(p + "k"), heads * qk);
            st.cV[l] = mm(mem, T, dim, g.f(p + "v"), heads * vd);
            zcrms(st.cK[l].data(), T * heads, qk, g.f(p + "k_norm").data());
        }
    }

    uint32_t engram_index(const vector<int> &tok, int pos, int oi, int h, int order) const {
        uint32_t seed = (uint32_t)(0x9E3779B9ull * (uint64_t)(oi * hashes + h + 1));
        uint32_t acc = seed;
        for (int j = 0; j < order; j++) {
            uint32_t tj = pos - j >= 0 ? (uint32_t)tok[pos - j] : 0u;
            acc = (acc ^ tj) * 0x01000193u;
        }
        acc ^= acc >> 15;
        return acc % (uint32_t)slots;
    }

    // feed token at st.pos, return logits for the next token
    Vec step(DecState &st, int token) const {
        const int pos = st.pos; st.tokens.push_back(token);
        const int n = lanes, nt = (int)orders.size() * hashes, sub = dim / nt;
        Vec x(dim); const Vec &emb = g.f("token_embd");
        for (int c = 0; c < dim; c++) x[c] = emb[(size_t)token * dim + c] * std::sqrt((float)dim);
        // engram keys / values for this position
        vector<Vec> ek(sites.size()), ev(sites.size());
        Vec e(dim);
        for (size_t s = 0; s < sites.size(); s++) {
            string p = "engram." + std::to_string(s) + ".";
            const Vec &tab = g.f(p + "tables");
            int ti = 0;
            for (size_t oi = 0; oi < orders.size(); oi++)
                for (int h = 0; h < hashes; h++, ti++) {
                    bool ok = pos >= orders[oi] - 1;
                    uint32_t idx = engram_index(st.tokens, pos, (int)oi, h, orders[oi]);
                    const float *row = &tab[((size_t)ti * slots + idx) * sub];
                    for (int z = 0; z < sub; z++) e[(size_t)ti * sub + z] = ok ? row[z] : 0.0f;
                }
            ek[s] = mm(e, 1, dim, g.f(p + "key"), dim);
            Vec vv = mm(e, 1, dim, g.f(p + "value"), dim);
            st.ev_hist[s].insert(st.ev_hist[s].end(), vv.begin(), vv.end());
            const Vec &tp = g.f(p + "taps"); ev[s].assign(dim, 0.0f);
            for (int j = 0; j < e_taps; j++) {
                int src = pos - j * e_dil; if (src < 0) continue;
                for (int c = 0; c < dim; c++) ev[s][c] += tp[(size_t)j * dim + c] * st.ev_hist[s][(size_t)src * dim + c];
            }
        }
        Vec X((size_t)n * dim);
        for (int i = 0; i < n; i++) std::copy(x.begin(), x.end(), &X[(size_t)i * dim]);
        Vec u(dim);
        for (int l = 0; l < dec_layers; l++) {
            Mix m = lane_mix(X.data(), 1, "dec", l, dec_layers, n);
            lane_in(X.data(), m, 1, n, u.data());
            Vec xb = u;
            for (size_t s = 0; s < sites.size(); s++) {
                if (sites[s] != l) continue;
                Vec a(dim), b(dim); rms_unit(xb.data(), dim, a.data()); rms_unit(ek[s].data(), dim, b.data());
                float d = 0; for (int c = 0; c < dim; c++) d += a[c] * b[c];
                float alpha = sigm(d / std::sqrt((float)dim));
                for (int c = 0; c < dim; c++) xb[c] += alpha * ev[s][c];
            }
            Vec y = decoder_block(st, xb, l, pos);
            for (int c = 0; c < dim; c++) y[c] -= u[c];
            lane_out(X.data(), m, 1, n, y.data());
        }
        Vec fin(dim, 0.0f);
        for (int c = 0; c < dim; c++) { float s = 0; for (int i = 0; i < n; i++) s += X[(size_t)i * dim + c]; fin[c] = s / n; }
        zcrms(fin.data(), 1, dim, g.f("dec.final_norm").data());
        st.pos++;
        return mm(fin, 1, dim, emb, vocab);
    }

    Vec decoder_block(DecState &st, const Vec &xin, int l, int pos) const {
        string p = "dec." + std::to_string(l);
        Vec x = xin;
        Vec hn = zcrms_c(x, 1, dim, g.f(p + ".ZCRMSNorm_0"));
        Vec q0 = mm(hn, 1, dim, g.f(p + ".attn.q"), heads * qk), k0 = mm(hn, 1, dim, g.f(p + ".attn.k"), kv_heads * qk),
            v0 = mm(hn, 1, dim, g.f(p + ".attn.v"), kv_heads * vd), gate = mm(hn, 1, dim, g.f(p + ".attn.gate"), heads * vd);
        st.qraw[l].insert(st.qraw[l].end(), q0.begin(), q0.end());
        st.kraw[l].insert(st.kraw[l].end(), k0.begin(), k0.end());
        st.vraw[l].insert(st.vraw[l].end(), v0.begin(), v0.end());
        auto tapped = [&](const Vec &hist, const Vec &tp, int w) {
            Vec r(w, 0.0f);
            for (int j = 0; j < taps; j++) {
                int src = pos - j; if (src < 0) continue;
                for (int c = 0; c < w; c++) r[c] += tp[(size_t)j * w + c] * hist[(size_t)src * w + c];
            }
            return r;
        };
        Vec q = taps ? tapped(st.qraw[l], g.f(p + ".attn.q_taps"), heads * qk) : q0;
        Vec k = taps ? tapped(st.kraw[l], g.f(p + ".attn.k_taps"), kv_heads * qk) : k0;
        Vec v = taps ? tapped(st.vraw[l], g.f(p + ".attn.v_taps"), kv_heads * vd) : v0;
        zcrms(q.data(), heads, qk, g.f(p + ".attn.q_norm").data());
        zcrms(k.data(), kv_heads, qk, g.f(p + ".attn.k_norm").data());
        for (int hh = 0; hh < heads; hh++) rope(&q[(size_t)hh * qk], qk, pos, theta);
        for (int hh = 0; hh < kv_heads; hh++) rope(&k[(size_t)hh * qk], qk, pos, theta);
        st.K[l].insert(st.K[l].end(), k.begin(), k.end());
        st.V[l].insert(st.V[l].end(), v.begin(), v.end());
        Vec att((size_t)heads * vd);
        attention(q.data(), 1, st.K[l].data(), st.V[l].data(), pos + 1, heads / kv_heads, pos, att.data());
        for (size_t z = 0; z < att.size(); z++) att[z] *= sigm(gate[z]);
        Vec y = mm(att, 1, heads * vd, g.f(p + ".attn.out"), dim);
        zcrms(y.data(), 1, dim, g.f(p + ".post_attn_norm").data());
        float ag = sigm(g.f(p + ".attn_gate")[0]);
        for (int c = 0; c < dim; c++) x[c] += ag * y[c];
        // cross-attention over the encoder memory (all heads have their own keys)
        hn = zcrms_c(x, 1, dim, g.f(p + ".cross_norm"));
        Vec cq = mm(hn, 1, dim, g.f(p + ".cross.q"), heads * qk), cg = mm(hn, 1, dim, g.f(p + ".cross.gate"), heads * vd);
        zcrms(cq.data(), heads, qk, g.f(p + ".cross.q_norm").data());
        Vec cat((size_t)heads * vd);
        // keys/values are per head: call attention with rep = 1 and kv heads = heads
        cross_attention(cq.data(), st.cK[l].data(), st.cV[l].data(), st.mem_len, cat.data());
        for (size_t z = 0; z < cat.size(); z++) cat[z] *= sigm(cg[z]);
        y = mm(cat, 1, heads * vd, g.f(p + ".cross.out"), dim);
        zcrms(y.data(), 1, dim, g.f(p + ".post_cross_norm").data());
        float cgate = sigm(g.f(p + ".cross_gate")[0]);
        for (int c = 0; c < dim; c++) x[c] += cgate * y[c];
        Vec h = hadamard(zcrms_c(x, 1, dim, g.f(p + ".pre_hada_norm")), 1, hada(p + ".hada"));
        for (int c = 0; c < dim; c++) x[c] += h[c];
        return x;
    }

    void cross_attention(const float *q, const float *K, const float *V, int n_keys, float *out) const {
        const float scale = 1.0f / std::sqrt((float)qk);
        vector<float> s(n_keys);
        for (int hh = 0; hh < heads; hh++) {
            const float *qv = q + (size_t)hh * qk; float mx = -INFINITY;
            for (int j = 0; j < n_keys; j++) {
                const float *kv = K + ((size_t)j * heads + hh) * qk; float d = 0;
                for (int z = 0; z < qk; z++) d += qv[z] * kv[z];
                s[j] = d * scale; mx = std::max(mx, s[j]);
            }
            float den = 0; for (int j = 0; j < n_keys; j++) { s[j] = std::exp(s[j] - mx); den += s[j]; }
            float *o = out + (size_t)hh * vd;
            for (int z = 0; z < vd; z++) o[z] = 0.0f;
            for (int j = 0; j < n_keys; j++) {
                const float *vv = V + ((size_t)j * heads + hh) * vd; float w = s[j] / den;
                for (int z = 0; z < vd; z++) o[z] += w * vv[z];
            }
        }
    }

    string detok(const vector<int> &ids) const {
        string out;
        for (int id : ids) {
            if (id < 0 || id >= vocab) continue;
            int t = types[id]; const string &pc = pieces[id];
            if (t == 4 && pc.size() == 6) { out.push_back((char)strtol(pc.substr(3, 2).c_str(), nullptr, 16)); continue; }
            if (t == 2 || t == 1) continue;
            out += pc;
        }
        out = utf8_replace(out);  // like Python bytes.decode("utf-8", "replace"), then U+2581 -> space
        string r; const string meta = "\xe2\x96\x81";  // U+2581
        for (size_t i = 0; i < out.size();) {
            if (out.compare(i, 3, meta) == 0) { r.push_back(' '); i += 3; } else r.push_back(out[i++]);
        }
        size_t a = r.find_first_not_of(" \t\n"), b = r.find_last_not_of(" \t\n");
        return a == string::npos ? "" : r.substr(a, b - a + 1);
    }
};

// ------------------------------------------------------------------------------------------------------- WAV
static Vec read_wav(const string &path, int want_rate) {
    std::ifstream in(path, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + path);
    vector<char> d((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
    if (d.size() < 12 || memcmp(d.data(), "RIFF", 4) || memcmp(d.data() + 8, "WAVE", 4)) throw std::runtime_error(path + ": not a WAV file");
    size_t at = 12; int fmt = 0, ch = 0, rate = 0, bits = 0; const char *data = nullptr; size_t nbytes = 0;
    while (at + 8 <= d.size()) {
        uint32_t sz; memcpy(&sz, &d[at + 4], 4);
        if (!memcmp(&d[at], "fmt ", 4)) {
            uint16_t f, c, b; uint32_t r; memcpy(&f, &d[at + 8], 2); memcpy(&c, &d[at + 10], 2); memcpy(&r, &d[at + 12], 4); memcpy(&b, &d[at + 22], 2);
            fmt = f; ch = c; rate = (int)r; bits = b;
            if (fmt == 0xFFFE && sz >= 26) { uint16_t sf; memcpy(&sf, &d[at + 32], 2); fmt = sf; }
        } else if (!memcmp(&d[at], "data", 4)) { data = &d[at + 8]; nbytes = std::min<size_t>(sz, d.size() - at - 8); }
        at += 8 + sz + (sz & 1);
    }
    if (!data || !ch) throw std::runtime_error(path + ": no fmt/data chunk");
    if (rate != want_rate) throw std::runtime_error(path + ": " + std::to_string(rate) + " Hz; convert to 16 kHz mono first (ffmpeg -i in -ar 16000 -ac 1 out.wav)");
    size_t width = bits / 8, frames = nbytes / (width * ch); Vec w(frames, 0.0f);
    for (size_t i = 0; i < frames; i++) {
        float s = 0;
        for (int c = 0; c < ch; c++) {
            const char *p = data + (i * ch + c) * width;
            if (fmt == 1 && bits == 16) { int16_t v; memcpy(&v, p, 2); s += v / 32768.0f; }
            else if (fmt == 1 && bits == 32) { int32_t v; memcpy(&v, p, 4); s += (float)(v / 2147483648.0); }
            else if (fmt == 1 && bits == 24) { int32_t v = (int32_t)((uint32_t)(uint8_t)p[0] << 8 | (uint32_t)(uint8_t)p[1] << 16 | (uint32_t)(uint8_t)p[2] << 24) >> 8; s += v / 8388608.0f; }
            else if (fmt == 3 && bits == 32) { float v; memcpy(&v, p, 4); s += v; }
            else throw std::runtime_error(path + ": unsupported WAV encoding (use 16-bit PCM or 32-bit float)");
        }
        w[i] = s / ch;
    }
    return w;
}

static string json_escape(const string &s) {
    string o;
    for (unsigned char c : s) {
        if (c == '"') o += "\\\""; else if (c == '\\') o += "\\\\"; else if (c == '\n') o += "\\n";
        else if (c < 0x20) { char b[8]; snprintf(b, sizeof b, "\\u%04x", c); o += b; } else o.push_back((char)c);
    }
    return o;
}

static void dump(const string &dir, const string &name, const Vec &v, const vector<int> &shape) {
    FILE *f = fopen((dir + "/" + name + ".f32").c_str(), "wb");
    if (!f) throw std::runtime_error("cannot write dump to " + dir);
    fwrite(v.data(), 4, v.size(), f); fclose(f);
    fprintf(stderr, "dump %s:", name.c_str()); for (int s : shape) fprintf(stderr, " %d", s); fprintf(stderr, "\n");
}

int main(int argc, char **argv) {
    string model, wav, lang, dump_dir, force;
    bool json = false;
    for (int i = 1; i < argc; i++) {
        string a = argv[i];
        auto next = [&]() { if (i + 1 >= argc) { fprintf(stderr, "%s needs a value\n", a.c_str()); exit(2); } return string(argv[++i]); };
        if (a == "-m" || a == "--model") model = next();
        else if (a == "-f" || a == "--file") wav = next();
        else if (a == "-l" || a == "--language") lang = next();
        else if (a == "--json") json = true;
        else if (a == "--dump") dump_dir = next();
        else if (a == "--force-tokens") force = next();
        else if (a == "-t" || a == "--threads") { next(); /* BLAS picks its own threads */ }
        else if (a == "-h" || a == "--help") {
            printf("usage: whistle-cli -m whistle-fleet2-F16.gguf -f clip.wav [-l LANG] [--json]\n"
                   "  16 kHz WAV (16/24/32-bit PCM or 32-bit float, mono or multi-channel), up to 30 s\n"
                   "  --dump DIR           write features / stem / encoder / step logits as .f32 for parity tests\n"
                   "  --force-tokens IDS   comma-separated ids fed to the decoder (with --dump: logits per step)\n");
            return 0;
        } else if (wav.empty() && a[0] != '-') wav = a;
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 2; }
    }
    if (model.empty() || wav.empty()) { fprintf(stderr, "usage: whistle-cli -m model.gguf -f clip.wav [-l LANG] [--json]\n"); return 2; }
    try {
        Whistle w; w.load(model);
        Vec audio = read_wav(wav, w.rate);
        if (audio.size() > (size_t)30 * w.rate) throw std::runtime_error("clip longer than 30 s: split it first");
        if (audio.size() < (size_t)w.hop * 8) throw std::runtime_error("clip too short");
        int T, len; Vec feat, st_out;
        Vec enc = w.encode(audio, T, len, dump_dir.empty() ? nullptr : &feat, dump_dir.empty() ? nullptr : &st_out);
        if (!dump_dir.empty()) {
            dump(dump_dir, "features", feat, {(int)(feat.size() / w.mels), w.mels});
            dump(dump_dir, "stem", st_out, {(int)(st_out.size() / w.dim), w.dim});
            dump(dump_dir, "encoder", enc, {T, w.dim});
            fprintf(stderr, "enc_len %d\n", len);
        }
        Whistle::DecState st; w.start(st, enc, T, len);
        vector<int> steps;
        if (!force.empty()) {
            vector<int> ids; size_t a = 0;
            while (a < force.size()) { size_t b = force.find(',', a); if (b == string::npos) b = force.size(); ids.push_back(atoi(force.substr(a, b - a).c_str())); a = b + 1; }
            Vec all;
            for (int id : ids) { Vec lg = w.step(st, id); all.insert(all.end(), lg.begin(), lg.end()); }
            if (!dump_dir.empty()) dump(dump_dir, "logits", all, {(int)ids.size(), w.vocab});
            return 0;
        }
        int tok = w.bos;
        for (int pos = 0; pos < w.max_tokens - 1; pos++) {
            Vec lg = w.step(st, tok);
            int pick = -1;
            if (pos == 0 && !lang.empty()) {
                auto it = std::find(w.languages.begin(), w.languages.end(), lang);
                if (it == w.languages.end()) throw std::runtime_error("language " + lang + " not in this model");
                pick = w.text + (int)(it - w.languages.begin());
            } else {
                float best = -INFINITY;
                for (int v = 0; v < w.vocab; v++) {
                    bool tag = v >= w.text;
                    if (tag != (pos == 0)) continue;
                    if (lg[v] > best) { best = lg[v]; pick = v; }
                }
            }
            if (pos == 0 && !dump_dir.empty()) dump(dump_dir, "logits0", lg, {w.vocab});
            steps.push_back(pick); tok = pick;
            if (pick == w.eos) break;
        }
        string language = w.languages[steps[0] - w.text];
        vector<int> ids;
        for (size_t i = 1; i < steps.size(); i++) if (steps[i] != w.eos && steps[i] != w.pad) ids.push_back(steps[i]);
        string text = w.detok(ids);
        if (json) printf("{\"text\": \"%s\", \"language\": \"%s\"}\n", json_escape(text).c_str(), language.c_str());
        else printf("%s\n", text.c_str());
    } catch (const std::exception &e) {
        fprintf(stderr, "whistle-cli: %s\n", e.what());
        return 1;
    }
    return 0;
}
