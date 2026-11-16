// rr2vk_build_pack: the weight pack (the format of rr2vk/export.py) built natively, without Python, from the
// pinned source library (rr2vk_src.h: byte ranges and their hashes) and the base pack (rr2vk/export.py
// --base: the hardware tables and launch constants). Every array is the one export.py writes: the same
// transforms (RR2.kw / kpro / kpool / khead in port/rr2.py), the same rounding, the same dtypes.
#include "rr2vk.h"
#include "rr2vk_src.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <map>
#include <string>
#include <vector>

namespace {

constexpr int CH[6] = {32, 64, 96, 128, 160, 160};   // channels of stage s (rr2.CH)
constexpr int ATT[6] = {64, 64, 128, 128, 256, 256};  // attention width of stage s (heads x 32)

using V = std::vector<double>;   // every value is an fp16 number held in a double

double h2d(uint16_t h) {
    const int e = h >> 10 & 31, m = h & 1023;
    const double v = e == 0 ? std::ldexp(m, -24) : e == 31 ? (m ? NAN : INFINITY) : std::ldexp(1024 + m, e - 25);
    return h >> 15 ? -v : v;
}

double rne16(double x) {   // hwmath.rne16: round to the fp16 grid (nearest even, subnormals, overflow to inf)
    if (x == 0 || std::isnan(x)) return x;
    int e;
    std::frexp(std::fabs(x), &e);   // |x| in [2^(e-1), 2^e)
    const double ulp = std::ldexp(1.0, std::max(e - 1, -14) - 10);
    const double r = std::nearbyint(x / ulp) * ulp;
    return std::fabs(r) > 65504 ? std::copysign(INFINITY, r) : r;
}

uint16_t d2h(double v) {   // encode a value that is on the fp16 grid
    const uint16_t s = std::signbit(v) ? 0x8000 : 0;
    const double a = std::fabs(v);
    if (a == 0) return s;
    if (std::isinf(a)) return s | 0x7c00;
    int e;
    std::frexp(a, &e);
    if (e - 1 < -14) return s | (uint16_t)std::ldexp(a, 24);
    return s | (uint16_t)((e - 1 + 15) << 10 | ((uint32_t)std::ldexp(a, 11 - e) - 1024));
}

double e4m3(double x) {    // clamp to +-448 and round to the nearest-even E4M3 value (RR2.We)
    x = std::fmin(std::fmax(x, -448.0), 448.0);
    if (x == 0) return x;
    int e;
    std::frexp(std::fabs(x), &e);
    const double q = std::ldexp(1.0, std::max(e - 1, -6) - 3);
    return std::nearbyint(x / q) * q;
}

struct Arr { std::string name; int dt; std::vector<char> data; uint32_t count; };

struct Builder {
    const std::vector<char> &src;
    std::map<std::string, const RR2Src *> idx;
    std::vector<Arr> out;
    std::string err;

    explicit Builder(const std::vector<char> &s) : src(s) {
        for (const RR2Src &r : RR2_SRC) idx[r.name] = &r;
    }
    const RR2Src &range(const std::string &n) {
        auto it = idx.find(n);
        if (it == idx.end()) throw std::string("no source range ") + n;
        return *it->second;
    }
    V raw(const std::string &n) {   // fp16 tensor as doubles
        const RR2Src &r = range(n);
        V v(r.bytes / 2);
        for (size_t i = 0; i < v.size(); i++) {
            uint16_t h;
            memcpy(&h, src.data() + r.off + 2 * i, 2);
            v[i] = h2d(h);
        }
        return v;
    }
    V mat(const std::string &n) {   // RR2.Wx 'w': E4M3-rounded matrix
        V v = raw(n);
        for (double &x : v) x = e4m3(x);
        return v;
    }
    void add16(const std::string &n, const V &v) {
        Arr a{n, 0, std::vector<char>(v.size() * 2), (uint32_t)v.size()};
        for (size_t i = 0; i < v.size(); i++) {
            const uint16_t h = d2h(v[i]);
            memcpy(a.data.data() + 2 * i, &h, 2);
        }
        out.push_back(std::move(a));
    }
    void add32(const std::string &n, const V &v) {
        Arr a{n, 1, std::vector<char>(v.size() * 4), (uint32_t)v.size()};
        for (size_t i = 0; i < v.size(); i++) {
            const float f = (float)v[i];
            memcpy(a.data.data() + 4 * i, &f, 4);
        }
        out.push_back(std::move(a));
    }
};

// rr2._swz: (N, K) -> [N/8][K/8][8][8]
V swz(const V &W, int N, int K) {
    V o(W.size());
    size_t j = 0;
    for (int n8 = 0; n8 < N / 8; n8++)
        for (int k8 = 0; k8 < K / 8; k8++)
            for (int i = 0; i < 8; i++)
                for (int k = 0; k < 8; k++) o[j++] = W[(size_t)(n8 * 8 + i) * K + k8 * 8 + k];
    return o;
}

// rr2.subpixel_major: (O, 4C) columns c*4 + sub -> sub*C + c
V subpix(const V &W, int O, int C) {
    V o(W.size());
    for (int r = 0; r < O; r++)
        for (int c = 0; c < C; c++)
            for (int s = 0; s < 4; s++) o[(size_t)r * 4 * C + s * C + c] = W[(size_t)r * 4 * C + c * 4 + s];
    return o;
}

// RR2.Wx 'pos' then rr2._pos_reg: rne16(sqrt(2) (R + R^T)) per head, in logit-tile order (NH, 2, 2, 4, 32, 8)
V posreg(const V &R, int NH) {
    const double s2 = std::sqrt(2.0);
    auto tok = [](int q, int c4, int hi, int s) { return 8 * (2 * (2 * s + hi) + (q >> 1)) + 2 * c4 + (q & 1); };
    V o((size_t)NH * 2 * 2 * 4 * 32 * 8);
    size_t j = 0;
    for (int h = 0; h < NH; h++)
        for (int s = 0; s < 2; s++)
            for (int t = 0; t < 2; t++)
                for (int d = 0; d < 4; d++)
                    for (int L = 0; L < 32; L++)
                        for (int k = 0; k < 8; k++) {
                            const int q = (L >> 2) & 3;
                            const int tq = tok(q, L & 3, L >> 4, s), tk = tok(q ^ d, k & 3, k >> 2, t);
                            const size_t b = (size_t)h * 4096;
                            o[j++] = rne16(s2 * (R[b + tq * 64 + tk] + R[b + tk * 64 + tq]));
                        }
    return o;
}

void build(Builder &B) {
    // transformer blocks (RR2.kw): Wq, Wk, pos, Wo, bo, W1, b1, W2, b2
    std::vector<std::pair<std::string, int>> pres;
    for (int s = 0; s < 6; s++) pres.push_back({"enc.stage" + std::to_string(s) + ".block0.", s});
    for (int s = 0; s < 5; s++)
        for (int b = 0; b < 2; b++) pres.push_back({"dec.stage" + std::to_string(s) + ".block" + std::to_string(b) + ".", s});
    for (auto &[p, s] : pres) {
        const int C = CH[s], A = ATT[s];
        B.add16(p + "Wq", swz(B.mat(p + "q_proj.weight"), A, C));
        B.add16(p + "Wk", swz(B.mat(p + "k_proj.weight"), A, C));
        B.add16(p + "pos", posreg(B.raw(p + "pos_embedding"), A / 32));
        B.add16(p + "Wo", swz(B.mat(p + "out_proj.weight"), C, A));
        B.add16(p + "bo", B.raw(p + "out_proj.bias"));
        B.add16(p + "W1", swz(B.mat(p + "ffn.0.weight"), 4 * C, C));
        B.add16(p + "b1", B.raw(p + "ffn.0.bias"));
        B.add16(p + "W2", swz(B.mat(p + "ffn.2.weight"), C, 4 * C));
        B.add16(p + "b2", B.raw(p + "ffn.2.bias"));
    }
    // block prologues (RR2.kpro): enc0 embed (mode 3, unrounded fp16, conv0 padded 43 -> 48 inputs)
    {
        const V w0 = B.raw("embed_conv0.weight");
        V p0(64 * 48, 0.0);
        for (int r = 0; r < 64; r++)
            for (int c = 0; c < 43; c++) p0[r * 48 + c] = w0[r * 43 + c];
        B.add16("pro3.0.0", swz(p0, 64, 48));
        B.add16("pro3.0.1", B.raw("embed_conv0.bias"));
        B.add16("pro3.0.2", swz(B.raw("embed_conv1.weight"), 32, 64));
        B.add16("pro3.0.3", B.raw("embed_conv1.bias"));
    }
    // enc1 patch merge (mode 1)
    B.add16("pro1.1.0", swz(subpix(B.mat("enc.stage0.pool.weight"), 64, 32), 64, 128));
    B.add16("pro1.1.1", B.raw("enc.stage0.pool.bias"));
    // decoder up-projections (mode 2): rows c*4 + sub of (4C, Cn), one matrix and one bias per subpixel
    for (int s = 0; s < 5; s++) {
        const int C = CH[s], Cn = CH[s + 1];
        const std::string n = "dec.stage" + std::to_string(s) + ".up.";
        const V Wu = B.mat(n + "weight"), bu = B.raw(n + "bias");
        V w, b;
        for (int sp = 0; sp < 4; sp++) {
            V m((size_t)C * Cn);
            for (int r = 0; r < C; r++)
                for (int c = 0; c < Cn; c++) m[(size_t)r * Cn + c] = Wu[(size_t)(r * 4 + sp) * Cn + c];
            const V z = swz(m, C, Cn);
            w.insert(w.end(), z.begin(), z.end());
            for (int r = 0; r < C; r++) b.push_back(bu[r * 4 + sp]);
        }
        B.add16("pro2." + std::to_string(s) + ".0", w);
        B.add16("pro2." + std::to_string(s) + ".1", b);
    }
    // encoder window pools (RR2.kpool)
    for (int s = 1; s < 5; s++) {
        const std::string n = "enc.stage" + std::to_string(s) + ".pool.";
        B.add16("pool" + std::to_string(s) + ".W", swz(subpix(B.mat(n + "weight"), CH[s + 1], CH[s]), CH[s + 1], 4 * CH[s]));
        B.add16("pool" + std::to_string(s) + ".b", B.raw(n + "bias"));
    }
    // hkpn / kpn heads (RR2.khead): E4M3 matrix, fp32 biases
    std::vector<std::string> heads;
    for (int s = 0; s < 6; s++) heads.push_back("enc.stage" + std::to_string(s) + ".hkpn");
    for (int s = 1; s < 5; s++) heads.push_back("dec.stage" + std::to_string(s) + ".kpn");
    for (const std::string &h : heads) {
        B.add16(h + ".W", B.mat(h + ".weight"));
        B.add32(h + ".b", B.raw(h + ".bias"));
    }
    for (int s = 0; s < 6; s++) B.add32("enc.stage" + std::to_string(s) + ".scale", B.raw("enc.stage" + std::to_string(s) + ".scale"));
    for (int s = 0; s < 5; s++) B.add32("dec.stage" + std::to_string(s) + ".scale", B.raw("dec.stage" + std::to_string(s) + ".scale"));
    // enc0 rounding-noise table (uint16 -> int32) and the post bicubic phase LUT (float32)
    {
        const RR2Src &r = B.range("noise");
        Arr a{"noise", 2, std::vector<char>(r.bytes * 2), (uint32_t)(r.bytes / 2)};
        for (uint32_t i = 0; i < a.count; i++) {
            uint16_t u;
            memcpy(&u, B.src.data() + r.off + 2 * i, 2);
            const int32_t v = u;
            memcpy(a.data.data() + 4 * i, &v, 4);
        }
        B.out.push_back(std::move(a));
        const RR2Src &l = B.range("lut");
        B.out.push_back({"lut", 1, std::vector<char>(B.src.begin() + l.off, B.src.begin() + l.off + l.bytes), (uint32_t)(l.bytes / 4)});
    }
}

uint64_t fnv(const char *p, uint64_t n) {
    uint64_t h = 0xcbf29ce484222325ull;
    for (uint64_t i = 0; i < n; i++) h = (h ^ (uint8_t)p[i]) * 0x100000001b3ull;
    return h;
}

std::filesystem::path fspath(const std::string &p) { return std::filesystem::u8path(p); }   // UTF-8 path

std::vector<char> readall(const char *path) {
    std::ifstream f(fspath(path), std::ios::binary);
    return f ? std::vector<char>(std::istreambuf_iterator<char>(f), {}) : std::vector<char>();
}

int fail(const std::string &m) {
    fprintf(stderr, "rr2vk_build_pack: %s\n", m.c_str());
    return 1;
}

}   // namespace

extern "C" int rr2vk_build_pack(const char *srcpath, const char *basepath, const char *outpath) {
    const std::vector<char> src = readall(srcpath);
    if (src.size() != RR2_SRC_SIZE) return fail(std::string("unexpected source file ") + srcpath);
    for (const RR2Src &r : RR2_SRC)
        if (fnv(src.data() + r.off, r.bytes) != r.fnv) return fail(std::string("source range mismatch: ") + r.name);
    const std::vector<char> base = readall(basepath);
    if (base.size() < 16 || memcmp(base.data(), "RR2VKPK1", 8)) return fail(std::string("bad base pack ") + basepath);

    Builder B(src);
    try {
        build(B);
    } catch (const std::string &e) {
        return fail(e);
    }
    // base entries after the built ones
    uint32_t n;
    memcpy(&n, base.data() + 8, 4);
    const size_t data0 = 16 + (size_t)n * 72;
    if (base.size() < data0) return fail("truncated base pack");
    static const int dsize[3] = {2, 4, 4};
    for (uint32_t i = 0; i < n; i++) {
        const char *e = base.data() + 16 + (size_t)i * 72;
        char name[57] = {};
        memcpy(name, e, 56);
        uint32_t dt, count;
        uint64_t off;
        memcpy(&dt, e + 56, 4);
        memcpy(&count, e + 60, 4);
        memcpy(&off, e + 64, 8);
        if (dt > 2 || data0 + off + (uint64_t)count * dsize[dt] > base.size()) return fail("bad base entry");
        const char *p = base.data() + data0 + off;
        B.out.push_back({name, (int)dt, std::vector<char>(p, p + (size_t)count * dsize[dt]), count});
    }

    std::vector<char> table, data;
    for (const Arr &a : B.out) {
        const size_t off = (data.size() + 255) & ~(size_t)255;
        data.resize(off);
        data.insert(data.end(), a.data.begin(), a.data.end());
        char e[72] = {};
        if (a.name.size() >= 56) return fail("name too long: " + a.name);
        memcpy(e, a.name.data(), a.name.size());
        const uint32_t dt = a.dt, cnt = a.count;
        const uint64_t o = off;
        memcpy(e + 56, &dt, 4);
        memcpy(e + 60, &cnt, 4);
        memcpy(e + 64, &o, 8);
        table.insert(table.end(), e, e + 72);
    }
    const std::string tmp = std::string(outpath) + ".tmp";
    {
        std::ofstream f(fspath(tmp), std::ios::binary);
        const uint32_t hdr[2] = {(uint32_t)B.out.size(), 0};
        f.write("RR2VKPK1", 8);
        f.write(reinterpret_cast<const char *>(hdr), 8);
        f.write(table.data(), table.size());
        f.write(data.data(), data.size());
        if (!f) return fail(std::string("cannot write ") + tmp);
    }
    std::error_code ec;
    std::filesystem::rename(fspath(tmp), fspath(outpath), ec);
    if (ec) return fail(std::string("cannot write ") + outpath);
    return 0;
}
