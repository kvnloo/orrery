// Orrery native C++17 spatial, rasterization, viewport, and facet kernels.
// Zero external C library dependencies: standard C++17 and Python.h only.
#define PY_SSIZE_T_CLEAN
#include <Python.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <string>
#include <vector>

namespace {

using U = uint32_t;
using L = uint64_t;
using H = uint16_t;
using B = uint8_t;

struct Point { float x, y; };
struct Vertex { H x, y; U rgba, mass, row; };
static_assert(sizeof(Vertex) == 16, "Vertex must be 16 bytes");

struct Moment {
    U n, row;
    double x, y, r2;
    void add(U index, Point p, U w) {
        const double px = p.x, py = p.y;
        n += w; row = index;
        x += w * px; y += w * py; r2 += w * (px * px + py * py);
    }
    void merge(const Moment& b) { n += b.n; x += b.x; y += b.y; r2 += b.r2; }
};
struct Entry { Moment m; U code, padding; };
struct Span { U first, end, lo, hi; };
static_assert(sizeof(Moment) == 32 && sizeof(Entry) == 40 && sizeof(Span) == 16, "Viewport layout mismatch");

struct Run { U first, start; };
struct Sum { U n, signature; double x, y, a, b; };
struct Term { U n, signature; };
static_assert(sizeof(Run) == 8 && sizeof(Sum) == 40 && sizeof(Term) == 8, "Facet layout mismatch");

struct Bounds {
    double x, y, right, bottom;
    bool contains(Point s) const { return s.x >= x && s.x <= right && s.y >= y && s.y <= bottom; }
    bool covers(double a, double b, double size) const { return x <= a && a + size <= right && y <= b && b + size <= bottom; }
    // Strict < (not <=) on the upper cell edge because quant(1.0) clamps into the rightmost/bottommost bin.
    bool outside(double a, double b, double size) const { return a > right || b > bottom || a + size < x || b + size < y; }
};

struct Access {
    const U* order;
    const Point* source;
    const Point* spatial;
    const U* weights;
    const H* const* columns;
    const H* const* reordered;
    inline Point position(U i) const { return spatial ? spatial[i] : source[order[i]]; }
    inline U code(U f, U i) const { return reordered ? reordered[f][i] : columns[f][order[i]]; }
    inline bool positive(U i) const { return !weights || weights[order[i]] != 0; }
};

struct Candidate {
    double x, y, d2;
    U row;
    void visit(Point p, U j) {
        double dx = p.x - x, dy = p.y - y, v = dx * dx + dy * dy;
        if (v < d2 || (v == d2 && j < row)) { d2 = v; row = j; }
    }
    bool reachable(double a, double b, double size) const {
        double dx = x - std::clamp(x, a, a + size);
        double dy = y - std::clamp(y, b, b + size);
        return dx * dx + dy * dy <= d2;
    }
};

struct Tile { U id; double x, y; };

static inline L spread(U v) {
    L x = v;
    x = (x | (x << 16)) & 0x0000ffff0000ffffULL;
    x = (x | (x <<  8)) & 0x00ff00ff00ff00ffULL;
    x = (x | (x <<  4)) & 0x0f0f0f0f0f0f0f0fULL;
    x = (x | (x <<  2)) & 0x3333333333333333ULL;
    x = (x | (x <<  1)) & 0x5555555555555555ULL;
    return x;
}

static inline U uninterleave(U x) {
    x &= 0x55555555u;
    x = (x | (x >> 1)) & 0x33333333u;
    x = (x | (x >> 2)) & 0x0f0f0f0fu;
    x = (x | (x >> 4)) & 0x00ff00ffu;
    return (x | (x >> 8)) & 0x0000ffffu;
}

static inline U ctz64(L v) {
#if defined(__GNUC__) || defined(__clang__)
    return static_cast<U>(__builtin_ctzll(v));
#else
    U c = 0;
    while ((v & 1ULL) == 0) { v >>= 1; ++c; }
    return c;
#endif
}

static inline U quant(double a) { return U(a > 0. ? std::min(a * 16777216., 16777215.) : 0.); }
static inline H coord(double x) { return H(x > 0. ? std::min(x * 65536., 65535.) : 0.); }
static inline U pack_rgba(double r, double g, double b, double a, double w) {
    auto q = [&](double x) { return U(std::clamp(x / w + 0.5, 0., 255.)); };
    return q(r) | (q(g) << 8) | (q(b) << 16) | (q(a) << 24);
}

template <class T>
static inline T* as_ptr(unsigned long long addr) {
    return reinterpret_cast<T*>(static_cast<uintptr_t>(addr));
}

template <class T>
static inline const T* as_cptr(unsigned long long addr) {
    return reinterpret_cast<const T*>(static_cast<uintptr_t>(addr));
}

struct Tables {
    float rgb[256];
    float power[65536];
    Tables() {
        for (int i = 0; i < 256; ++i) rgb[i] = std::pow(float(i) / 255.f, 1.36f);
        for (int i = 0; i < 65536; ++i) {
            float e = std::log2(i + 1.f);
            power[i] = std::min(2.1f, .075f + .047f * e + .0085f * e * e);
        }
    }
};
const Tables lut;

struct Color { float r, g, b; };
inline void blend(Color& a, Color c, float p) { a.r += c.r * p; a.g += c.g * p; a.b += c.b * p; }
inline float smooth(float x) { x = std::clamp(x, 0.f, 1.f); return x * x * (3.f - 2.f * x); }

template <class Data>
void closest(Candidate& c, const L* keys, const Data& v,
             U field, U id, U lo, U hi, U z, L prefix, double x, double y, double w) {
    if (lo == hi || !c.reachable(x, y, w)) return;
    if (hi - lo <= 96 || z == 22) {
        for (U i = lo; i < hi; ++i) if (v.positive(i) && v.code(field, i) == id) c.visit(v.position(i), v.order[i]);
        return;
    }
    w /= 2;
    U first = U(c.x >= x + w) + 2 * U(c.y >= y + w);
    U pos[5] = {lo, 0, 0, 0, hi};
    for (U i = 1; i < 4; ++i)
        pos[i] = U(std::lower_bound(keys + pos[i - 1], keys + hi, (prefix * 4 + i) << (46 - 2 * z)) - keys);
    for (U i = 0; i < 4; ++i) {
        U q = i ^ first;
        if (pos[q] != pos[q + 1])
            closest(c, keys, v, field, id, pos[q], pos[q + 1], z + 1, prefix * 4 + q,
                    x + (q & 1) * w, y + (q >> 1) * w, w);
    }
}

template <class Data, class Visit>
void cut(const L* keys, const Data& v,
         const Bounds& b, U lo, U hi, U z, L prefix, double x, double y, double w, Visit& visit) {
    if (lo == hi || b.outside(x, y, w)) return;
    if (b.covers(x, y, w)) { for (U i = lo; i < hi; ++i) visit(i); return; }
    if (hi - lo <= 128 || z == 22) {
        for (U i = lo; i < hi; ++i) if (b.contains(v.position(i))) visit(i);
        return;
    }
    auto start = lo;
    w /= 2;
    for (U q = 0; q < 4; ++q) {
        L child = prefix * 4 + q;
        U end = q == 3 ? hi : U(std::lower_bound(keys + start, keys + hi, (child + 1) << (46 - 2 * z)) - keys);
        if (start != end) cut(keys, v, b, start, end, z + 1, child, x + (q & 1) * w, y + (q >> 1) * w, w, visit);
        start = end;
    }
}

struct Filter {
    const U* order;
    const Point* xy;
    const Point* sorted;
    const H* sig;
    const B* allow;
    const H* const* values;
    inline Point position(U i) const { return sorted ? sorted[i] : xy[order[i]]; }
    inline U code(U f, U i) const { return allow[sig[i]] ? values[f][sig[i]] : UINT32_MAX; }
    inline bool positive(U) const { return true; }
};

struct FileGuard {
    FILE* f;
    explicit FileGuard(const char* path) : f(std::fopen(path, "wb")) {}
    ~FileGuard() { if (f) std::fclose(f); }
    bool finish() { bool ok = std::fclose(f) == 0; f = nullptr; return ok; }
};

static bool extract_ptrs(PyObject* seq, std::vector<unsigned long long>& out) {
    PyObject* fast = PySequence_Fast(seq, "Expected a sequence of pointer integers");
    if (!fast) return false;
    Py_ssize_t len = PySequence_Fast_GET_SIZE(fast);
    out.resize(static_cast<size_t>(len));
    for (Py_ssize_t i = 0; i < len; ++i) {
        PyObject* item = PySequence_Fast_GET_ITEM(fast, i);
        unsigned long long v = PyLong_AsUnsignedLongLong(item);
        if (v == static_cast<unsigned long long>(-1) && PyErr_Occurred()) {
            Py_DECREF(fast);
            return false;
        }
        out[static_cast<size_t>(i)] = v;
    }
    Py_DECREF(fast);
    return true;
}

static bool extract_u32s(PyObject* seq, std::vector<U>& out) {
    PyObject* fast = PySequence_Fast(seq, "Expected a sequence of integers");
    if (!fast) return false;
    Py_ssize_t len = PySequence_Fast_GET_SIZE(fast);
    out.resize(static_cast<size_t>(len));
    for (Py_ssize_t i = 0; i < len; ++i) {
        PyObject* item = PySequence_Fast_GET_ITEM(fast, i);
        unsigned long v = PyLong_AsUnsignedLong(item);
        if (v == static_cast<unsigned long>(-1) && PyErr_Occurred()) {
            Py_DECREF(fast);
            return false;
        }
        out[static_cast<size_t>(i)] = static_cast<U>(v);
    }
    Py_DECREF(fast);
    return true;
}

static bool extract_bytes_list(PyObject* seq, std::vector<std::string>& out) {
    PyObject* fast = PySequence_Fast(seq, "Expected a sequence of bytes paths");
    if (!fast) return false;
    Py_ssize_t len = PySequence_Fast_GET_SIZE(fast);
    out.resize(static_cast<size_t>(len));
    for (Py_ssize_t i = 0; i < len; ++i) {
        PyObject* item = PySequence_Fast_GET_ITEM(fast, i);
        const char* s = nullptr;
        Py_ssize_t slen = 0;
        if (PyBytes_Check(item)) {
            if (PyBytes_AsStringAndSize(item, const_cast<char**>(&s), &slen) < 0) {
                Py_DECREF(fast);
                return false;
            }
            out[static_cast<size_t>(i)].assign(s, static_cast<size_t>(slen));
        } else if (PyUnicode_Check(item)) {
            s = PyUnicode_AsUTF8AndSize(item, &slen);
            if (!s) {
                Py_DECREF(fast);
                return false;
            }
            out[static_cast<size_t>(i)].assign(s, static_cast<size_t>(slen));
        } else {
            PyErr_SetString(PyExc_TypeError, "Path entries must be str or bytes");
            Py_DECREF(fast);
            return false;
        }
    }
    Py_DECREF(fast);
    return true;
}

// 1. build(n, xy, keys, rows) -> int
PyObject* py_build(PyObject*, PyObject* args) {
    unsigned int n;
    unsigned long long xy_a, keys_a, rows_a;
    if (!PyArg_ParseTuple(args, "IKKK", &n, &xy_a, &keys_a, &rows_a)) return nullptr;
    const Point* xy = as_cptr<Point>(xy_a);
    L* keys = as_ptr<L>(keys_a);
    U* rows = as_ptr<U>(rows_a);
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    try {
        std::unique_ptr<L[]> kt(new L[n]);
        std::unique_ptr<U[]> rt(new U[n]);
        L* k = keys; L* nk = kt.get();
        U* r = rows; U* nr = rt.get();
        for (U i = 0; i < n; ++i) {
            k[i] = spread(quant(xy[i].x)) | (spread(quant(xy[i].y)) << 1);
            r[i] = i;
        }
        for (int shift = 0; shift < 48; shift += 12) {
            U hist[4096] = {};
            for (U i = 0; i < n; ++i) hist[(k[i] >> shift) & 4095]++;
            U t = 0;
            for (U& v : hist) { U last = t; t += v; v = last; }
            for (U i = 0; i < n; ++i) {
                U at = hist[(k[i] >> shift) & 4095]++;
                nk[at] = k[i];
                nr[at] = r[i];
            }
            std::swap(k, nk);
            std::swap(r, nr);
        }
        rc = 0;
    } catch (...) {
        rc = -1;
    }
    Py_END_ALLOW_THREADS
    return PyLong_FromLong(rc);
}

// 2. encode(...) -> int
PyObject* py_encode(PyObject*, PyObject* args) {
    unsigned int n, z, tx, ty;
    int leaf;
    unsigned long long keys_a, rows_a, xy_a, colors_a, ids_a, keep_a, weights_a, out_a;
    if (!PyArg_ParseTuple(args, "IKKKKKKKIIIiK",
                          &n, &keys_a, &rows_a, &xy_a, &colors_a, &ids_a, &keep_a, &weights_a,
                          &z, &tx, &ty, &leaf, &out_a)) return nullptr;
    if (z > 14) {
        PyErr_SetString(PyExc_ValueError, "Zoom level must be in 0..14");
        return nullptr;
    }
    const L* keys = as_cptr<L>(keys_a);
    const U* rows = as_cptr<U>(rows_a);
    const Point* xy = as_cptr<Point>(xy_a);
    const U* colors = as_cptr<U>(colors_a);
    const H* ids = as_cptr<H>(ids_a);
    const B* keep = as_cptr<B>(keep_a);
    const U* weights = as_cptr<U>(weights_a);
    Vertex* out = as_ptr<Vertex>(out_a);
    U used = 0;
    Py_BEGIN_ALLOW_THREADS
    const double scale = double(1u << z);
    const U shift = 32 - 2 * z;
    for (U i = 0; i < n;) {
        L bin = keys[i] >> shift;
        double x = 0, y = 0, r = 0, g = 0, b = 0, a = 0;
        L w = 0; U id = 0, nrows = 0;
        do {
            U j = rows[i++];
            if (keep && !keep[j]) continue;
            U amt = weights ? weights[j] : 1;
            if (!amt) continue;
            U col = colors[ids ? ids[j] : j];
            x += double(xy[j].x) * amt; y += double(xy[j].y) * amt;
            r += double(col & 255) * amt; g += double((col >> 8) & 255) * amt;
            b += double((col >> 16) & 255) * amt; a += double((col >> 24) & 255) * amt;
            w += amt; id = j; nrows++;
        } while (!leaf && i < n && (keys[i] >> shift) == bin);
        if (w) {
            out[used++] = {
                coord(x / w * scale - tx),
                coord(y / w * scale - ty),
                pack_rgba(r, g, b, a, double(w)),
                U(w),
                nrows == 1 ? id : UINT32_MAX
            };
        }
    }
    Py_END_ALLOW_THREADS
    return PyLong_FromUnsignedLong(used);
}

// 3. encode_numeric(...) -> int
PyObject* py_encode_numeric(PyObject*, PyObject* args) {
    unsigned int n, z, tx, ty;
    int leaf;
    double low, high;
    unsigned long long keys_a, rows_a, xy_a, ramp_a, values_a, keep_a, weights_a, out_a;
    if (!PyArg_ParseTuple(args, "IKKKKKKKIIIiddK",
                          &n, &keys_a, &rows_a, &xy_a, &ramp_a, &values_a, &keep_a, &weights_a,
                          &z, &tx, &ty, &leaf, &low, &high, &out_a)) return nullptr;
    if (z > 14) {
        PyErr_SetString(PyExc_ValueError, "Zoom level must be in 0..14");
        return nullptr;
    }
    const L* keys = as_cptr<L>(keys_a);
    const U* rows = as_cptr<U>(rows_a);
    const Point* xy = as_cptr<Point>(xy_a);
    const U* ramp = as_cptr<U>(ramp_a);
    const float* values = as_cptr<float>(values_a);
    const B* keep = as_cptr<B>(keep_a);
    const U* weights = as_cptr<U>(weights_a);
    Vertex* out = as_ptr<Vertex>(out_a);
    U used = 0;
    Py_BEGIN_ALLOW_THREADS
    const double scale = double(1u << z);
    const U shift = 32 - 2 * z;
    for (U i = 0; i < n;) {
        L bin = keys[i] >> shift;
        double x = 0, y = 0, total = 0;
        L mass = 0, valid = 0; U id = 0, count = 0;
        do {
            U j = rows[i++];
            if (keep && !keep[j]) continue;
            U amt = weights ? weights[j] : 1;
            if (!amt) continue;
            x += double(xy[j].x) * amt; y += double(xy[j].y) * amt;
            if (std::isfinite(values[j])) { total += double(values[j]) * amt; valid += amt; }
            mass += amt; id = j; count++;
        } while (!leaf && i < n && (keys[i] >> shift) == bin);
        if (mass) {
            U color = 0x33635446u;
            if (valid) {
                U idx = U(std::clamp((total / valid - low) / std::max(1e-12, high - low) * 255. + .5, 0., 255.));
                color = (ramp[idx] & 0xffffffu) | (U(50. + 205. * valid / mass + .5) << 24);
            }
            out[used++] = {
                coord(x / mass * scale - tx),
                coord(y / mass * scale - ty),
                color,
                U(mass),
                count == 1 ? id : UINT32_MAX
            };
        }
    }
    Py_END_ALLOW_THREADS
    return PyLong_FromUnsignedLong(used);
}

// 4. select_rows(...) -> int
PyObject* py_select_rows(PyObject*, PyObject* args) {
    unsigned int n, k;
    unsigned long long xy_a, rows_a, keep_a, bounds_a, poly_a, out_a;
    if (!PyArg_ParseTuple(args, "IKKKKIKK",
                          &n, &xy_a, &rows_a, &keep_a, &bounds_a, &k, &poly_a, &out_a)) return nullptr;
    const Point* xy = as_cptr<Point>(xy_a);
    const U* rows = as_cptr<U>(rows_a);
    const B* keep = as_cptr<B>(keep_a);
    const double* bounds = as_cptr<double>(bounds_a);
    const double* poly = as_cptr<double>(poly_a);
    U* out = as_ptr<U>(out_a);
    U count = 0;
    Py_BEGIN_ALLOW_THREADS
    for (U i = 0; i < n; ++i) {
        U row = rows ? rows[i] : i;
        double x = xy[row].x, y = xy[row].y;
        if (!(x >= bounds[0]) || !(y >= bounds[1]) || !(x <= bounds[2]) || !(y <= bounds[3]) || (keep && !keep[row])) continue;
        if (k) {
            bool in = false;
            for (U j = 0, last = k - 1; j < k; last = j++) {
                double y1 = poly[j * 2 + 1], y2 = poly[last * 2 + 1];
                if ((y1 > y) != (y2 > y) && x < (poly[last * 2] - poly[j * 2]) * (y - y1) / (y2 - y1) + poly[j * 2])
                    in = !in;
            }
            if (!in) continue;
        }
        out[count++] = row;
    }
    Py_END_ALLOW_THREADS
    return PyLong_FromUnsignedLong(count);
}

// 5. summarize(...) -> None
PyObject* py_summarize(PyObject*, PyObject* args) {
    unsigned int n;
    unsigned long long rows_a, xy_a, values_a, weight_a, stats_a, nearest_a;
    if (!PyArg_ParseTuple(args, "IKKKKKK",
                          &n, &rows_a, &xy_a, &values_a, &weight_a, &stats_a, &nearest_a)) return nullptr;
    const U* rows = as_cptr<U>(rows_a);
    const Point* xy = as_cptr<Point>(xy_a);
    const H* values = as_cptr<H>(values_a);
    const U* weight = as_cptr<U>(weight_a);
    double* stats = as_ptr<double>(stats_a);
    U* nearest = as_ptr<U>(nearest_a);
    Py_BEGIN_ALLOW_THREADS
    if (n) {
        U maxv = 0;
        for (U i = 0; i < n; ++i) {
            U j = rows ? rows[i] : i;
            U wi = weight ? weight[j] : 1u;
            if (!wi) continue;
            U v = values[j];
            if (v > maxv) maxv = v;
            double* p = stats + v * 6;
            double w = wi;
            p[0] += w;
            p[1] += w * xy[j].x;
            p[2] += w * xy[j].y;
            p[3] += w * xy[j].x * xy[j].x;
            p[4] += w * xy[j].y * xy[j].y;
        }
        for (U v = 0; v <= maxv; ++v) {
            double* p = stats + v * 6;
            if (p[0]) {
                p[1] /= p[0]; p[2] /= p[0]; p[3] /= p[0]; p[4] /= p[0];
                p[5] = std::numeric_limits<double>::infinity();
            }
        }
        for (U i = 0; i < n; ++i) {
            U j = rows ? rows[i] : i;
            if (weight && !weight[j]) continue;
            U v = values[j];
            double* p = stats + v * 6;
            double dx = xy[j].x - p[1], dy = xy[j].y - p[2], d = dx * dx + dy * dy;
            if (d < p[5] || (d == p[5] && j < nearest[v])) { p[5] = d; nearest[v] = j; }
        }
    }
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

// 6. rasterize(...) -> int
PyObject* py_rasterize(PyObject*, PyObject* args) {
    unsigned long long pix_a, src_a;
    unsigned int edge, n, offX, offY, side;
    float factor, glow;
    if (!PyArg_ParseTuple(args, "KIKIIIIff",
                          &pix_a, &edge, &src_a, &n, &offX, &offY, &side, &factor, &glow)) return nullptr;
    B* pixels = as_ptr<B>(pix_a);
    const Vertex* src = as_cptr<Vertex>(src_a);
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    if (!n) {
        rc = 0;
    } else if (!side || side > 1024 || L(side) + L(offX) > L(edge) || L(side) + L(offY) > L(edge)) {
        rc = -1;
    } else {
        const U stride = side + 6;
        thread_local std::vector<Color> sums;
        sums.resize(stride * stride);
        std::fill(sums.begin(), sums.end(), Color{0.f, 0.f, 0.f});
        float cell = smooth((glow - 1.1f) / 2.2f);
        for (U i = 0; i < n; ++i) {
            auto v = src[i];
            const float x = v.x * (side / 65536.f) + 2.5f;
            const float y = v.y * (side / 65536.f) + 2.5f;
            const U u = U(x), w = U(y);
            float a = x - u, b = y - w;
            const float en = lut.power[std::min(v.mass, 65535u)];
            const float power = ((1.f - cell) * en + cell * .94f) * ((v.rgba >> 24) / 255.f) * factor;
            Color c = {
                lut.rgb[v.rgba & 255] * power,
                lut.rgb[(v.rgba >> 8) & 255] * power,
                lut.rgb[(v.rgba >> 16) & 255] * power
            };
            Color* t = sums.data() + w * stride + u;
            blend(t[0], c, (1.f - a) * (1.f - b));
            blend(t[1], c, a * (1.f - b));
            blend(t[stride], c, (1.f - a) * b);
            blend(t[stride + 1], c, a * b);
        }
        for (U y = 0; y < side; ++y) {
            B* dest = pixels + ((y + offY) * edge + offX) * 3;
            for (U x = 0; x < side; ++x) {
                const Color& c = sums[(y + 3) * stride + x + 3];
                float lum = std::max(c.r, std::max(c.g, c.b));
                float p = 255.f / (.89f + lum);
                *dest++ = B(std::min(255.f, p * c.r + .5f));
                *dest++ = B(std::min(255.f, p * c.g + .5f));
                *dest++ = B(std::min(255.f, p * c.b + .5f));
            }
        }
        rc = 0;
    }
    Py_END_ALLOW_THREADS
    return PyLong_FromLong(rc);
}

// 7. pack8(points, count, out) -> (unit: int, mass: int)
PyObject* py_pack8(PyObject*, PyObject* args) {
    unsigned long long pts_a, out_a;
    unsigned int count;
    if (!PyArg_ParseTuple(args, "KIK", &pts_a, &count, &out_a)) return nullptr;
    const Vertex* points = as_cptr<Vertex>(pts_a);
    B* out = as_ptr<B>(out_a);
    uint64_t total = 0;
    Py_BEGIN_ALLOW_THREADS
    for (U i = 0; i < count; ++i) {
        Vertex v = points[i];
        total += v.mass;
        std::memcpy(out + 8 * i, &v, 8);
    }
    Py_END_ALLOW_THREADS
    return Py_BuildValue("(iK)", total == count ? 1 : 0, static_cast<unsigned long long>(total));
}

// 8. density(...) -> int
PyObject* py_density(PyObject*, PyObject* args) {
    unsigned long long rgb_a, keys_a, sorted_a, palette_a;
    unsigned int n, z;
    float scale, cell;
    if (!PyArg_ParseTuple(args, "KKKKIIff",
                          &rgb_a, &keys_a, &sorted_a, &palette_a, &n, &z, &scale, &cell)) return nullptr;
    B* rgb = as_ptr<B>(rgb_a);
    const L* keys = as_cptr<L>(keys_a);
    const H* sorted = as_cptr<H>(sorted_a);
    const U* palette = as_cptr<U>(palette_a);
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    if (!n || z > 14) {
        rc = -1;
    } else {
        const U shift = 32 - 2 * z;
        for (U i = 0; i < n;) {
            U start = i;
            const U bin = U((keys[i] >> shift) & 65535u);
            uint64_t r = 0, g = 0, b = 0;
            do {
                U c = palette[sorted[i++]];
                r += c & 255; g += (c >> 8) & 255; b += (c >> 16) & 255;
            } while (i < n && U((keys[i] >> shift) & 65535u) == bin);
            U cnt = i - start;
            auto mean = [&](uint64_t sum) { return lut.rgb[U((sum + (cnt >> 1)) / cnt)]; };
            float rr = mean(r), gg = mean(g), bb = mean(b);
            float intensity = ((1.f - cell) * lut.power[std::min(cnt, 65535u)] + cell * .94f) * scale;
            float q = 255.f * intensity / (.89f + intensity * std::max({rr, gg, bb}));
            B* dest = rgb + 3 * (uninterleave(bin) + 256 * uninterleave(bin >> 1));
            dest[0] = B(std::min(255.f, q * rr + .5f));
            dest[1] = B(std::min(255.f, q * gg + .5f));
            dest[2] = B(std::min(255.f, q * bb + .5f));
        }
        rc = 0;
    }
    Py_END_ALLOW_THREADS
    return PyLong_FromLong(rc);
}

// 9. build_views(...) -> int
PyObject* py_build_views(PyObject*, PyObject* args) {
    unsigned int n, z;
    unsigned long long xy_a, keys_a, order_a, weights_a;
    PyObject *cols_obj, *sizes_obj, *names_obj;
    if (!PyArg_ParseTuple(args, "IKKKKIOOO",
                          &n, &xy_a, &keys_a, &order_a, &weights_a, &z,
                          &cols_obj, &sizes_obj, &names_obj)) return nullptr;
    std::vector<unsigned long long> col_addrs;
    std::vector<U> sizes;
    std::vector<std::string> names;
    if (!extract_ptrs(cols_obj, col_addrs) || !extract_u32s(sizes_obj, sizes) || !extract_bytes_list(names_obj, names))
        return nullptr;
    U nf = static_cast<U>(col_addrs.size());
    if (sizes.size() != nf || names.size() != nf) {
        PyErr_SetString(PyExc_ValueError, "Mismatched field lists in build_views");
        return nullptr;
    }
    std::vector<const H*> columns(nf);
    for (U f = 0; f < nf; ++f) columns[f] = as_cptr<H>(col_addrs[f]);
    const Point* xy = as_cptr<Point>(xy_a);
    const L* keys = as_cptr<L>(keys_a);
    const U* order = as_cptr<U>(order_a);
    const U* weights = as_cptr<U>(weights_a);
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    try {
        if (z > 12 || !n || !nf) {
            rc = -1;
        } else {
            U bins = 1u << (2 * z);
            std::vector<std::vector<Moment>> sums(nf);
            std::vector<std::vector<Span>> spans(nf, std::vector<Span>(bins));
            std::vector<std::vector<Entry>> entries(nf);
            std::vector<std::vector<U>> active(nf);
            for (U j = 0; j < nf; ++j) sums[j].resize(sizes[j]);
            U start = 0;
            for (U tile = 0; tile < bins && rc == 0; ++tile) {
                U end = U(std::lower_bound(keys + start, keys + n, L(tile + 1) << (48 - 2 * z)) - keys);
                for (U i = start; i < end && rc == 0; ++i) {
                    U row = order[i];
                    U w = weights ? weights[row] : 1;
                    if (!w) continue;
                    Point p = xy[row];
                    for (U f = 0; f < nf; ++f) {
                        U id = columns[f][row];
                        if (id >= sizes[f]) { rc = -2; break; }
                        Moment& m = sums[f][id];
                        if (m.n == 0) active[f].push_back(id);
                        m.add(row, p, w);
                    }
                }
                for (U f = 0; f < nf; ++f) {
                    auto& col = entries[f];
                    U first = U(col.size());
                    for (U id : active[f]) { col.push_back({sums[f][id], id, 0}); sums[f][id] = {}; }
                    active[f].clear();
                    spans[f][tile] = {first, U(col.size()), start, end};
                }
                start = end;
            }
            if (rc == 0 && start != n) rc = -3;
            for (U f = 0; f < nf && rc == 0; ++f) {
                FILE* fp = std::fopen(names[f].c_str(), "wb");
                if (!fp) { rc = -4; break; }
                auto k = entries[f].size();
                bool ok = std::fwrite(spans[f].data(), sizeof(Span), bins, fp) == bins &&
                          std::fwrite(entries[f].data(), sizeof(Entry), k, fp) == k;
                if (std::fclose(fp) != 0 || !ok) { rc = -5; break; }
            }
        }
    } catch (...) {
        rc = -6;
    }
    Py_END_ALLOW_THREADS
    return PyLong_FromLong(rc);
}

// 10. view_stats(...) -> int
PyObject* py_view_stats(PyObject*, PyObject* args) {
    unsigned int n, z, limit;
    unsigned long long xy_a, keys_a, order_a, weights_a, bounds_a, output_a, sorted_xy_a;
    PyObject *cols_obj, *sizes_obj, *data_obj, *sorted_cols_obj;
    if (!PyArg_ParseTuple(args, "IKKKKIOOOKIKKO",
                          &n, &xy_a, &keys_a, &order_a, &weights_a, &z,
                          &cols_obj, &sizes_obj, &data_obj,
                          &bounds_a, &limit, &output_a, &sorted_xy_a, &sorted_cols_obj)) return nullptr;
    std::vector<unsigned long long> col_addrs, data_addrs, sc_addrs;
    std::vector<U> sizes;
    if (!extract_ptrs(cols_obj, col_addrs) || !extract_u32s(sizes_obj, sizes) || !extract_ptrs(data_obj, data_addrs))
        return nullptr;
    U nf = static_cast<U>(col_addrs.size());
    if (sizes.size() != nf || data_addrs.size() != nf) {
        PyErr_SetString(PyExc_ValueError, "Mismatched field lists in view_stats");
        return nullptr;
    }
    bool has_sorted_cols = (sorted_cols_obj != Py_None);
    if (has_sorted_cols) {
        if (!extract_ptrs(sorted_cols_obj, sc_addrs) || sc_addrs.size() != nf) return nullptr;
    }
    std::vector<const H*> columns(nf), sorted_columns;
    std::vector<const Span*> data(nf);
    for (U f = 0; f < nf; ++f) {
        columns[f] = as_cptr<H>(col_addrs[f]);
        data[f] = as_cptr<Span>(data_addrs[f]);
    }
    if (has_sorted_cols) {
        sorted_columns.resize(nf);
        for (U f = 0; f < nf; ++f) sorted_columns[f] = as_cptr<H>(sc_addrs[f]);
    }
    const Point* xy = as_cptr<Point>(xy_a);
    const L* keys = as_cptr<L>(keys_a);
    const U* order = as_cptr<U>(order_a);
    const U* weights = as_cptr<U>(weights_a);
    const Bounds* bounds = as_cptr<Bounds>(bounds_a);
    Moment* output = as_ptr<Moment>(output_a);
    const Point* sorted_xy = as_cptr<Point>(sorted_xy_a);
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    if (!n || z > 12 || !nf) {
        rc = -1;
    } else {
        try {
            const auto& b = *bounds;
            Access v{order, xy, sorted_xy, weights, columns.data(), has_sorted_cols ? sorted_columns.data() : nullptr};
            U bins = 1u << (2 * z);
            double w = 1. / double(1u << z);
            std::vector<const Entry*> blocks(nf);
            std::vector<Moment*> sums(nf);
            std::vector<std::vector<Candidate>> best(nf);
            std::vector<Tile> whole;
            std::vector<U> partial;
            U stride = 0;
            for (U f = 0; f < nf; ++f) {
                blocks[f] = reinterpret_cast<const Entry*>(data[f] + bins);
                sums[f] = output + stride;
                stride += sizes[f];
                best[f].resize(sizes[f]);
            }
            for (U id = 0; id < bins; ++id) {
                auto r = data[0][id];
                if (r.lo == r.hi) continue;
                double x = uninterleave(id) * w, y = uninterleave(id >> 1) * w;
                if (b.outside(x, y, w)) continue;
                if (b.covers(x, y, w)) {
                    whole.push_back({id, x, y});
                    for (U f = 0; f < nf; ++f) {
                        auto span = data[f][id];
                        const auto* col = blocks[f];
                        for (U t = span.first; t < span.end; ++t) sums[f][col[t].code].merge(col[t].m);
                    }
                } else {
                    auto visit = [&](U i) {
                        U row = order[i];
                        U mass = weights ? weights[row] : 1;
                        if (!mass) return;
                        auto p = v.position(i);
                        partial.push_back(i);
                        for (U f = 0; f < nf; ++f) sums[f][v.code(f, i)].add(row, p, mass);
                    };
                    cut(keys, v, b, r.lo, r.hi, z, id, x, y, w, visit);
                }
            }
            for (U f = 0; f < nf; ++f) {
                std::vector<U> ids;
                for (U j = 0; j < sizes[f]; ++j) if (sums[f][j].n) ids.push_back(j);
                auto stronger = [&](U i, U j) {
                    auto x = sums[f][i].n, y = sums[f][j].n;
                    return x == y ? i < j : x > y;
                };
                U width = std::min(limit, U(ids.size()));
                std::partial_sort(ids.begin(), ids.begin() + width, ids.end(), stronger);
                for (auto& c : best[f]) c.d2 = -1;
                for (U k = 0; k < width; ++k) {
                    U id = ids[k];
                    auto& m = sums[f][id];
                    best[f][id] = {m.x / m.n, m.y / m.n, std::numeric_limits<double>::infinity(), 0};
                }
            }
            auto point = [&](U i) {
                const Point p = v.position(i);
                for (U f = 0; f < nf; ++f) {
                    auto& c = best[f][v.code(f, i)];
                    if (c.d2 >= 0) c.visit(p, order[i]);
                }
            };
            for (U j : partial) point(j);
            for (auto a : whole) for (U f = 0; f < nf; ++f) {
                auto r = data[f][a.id];
                const auto* col = blocks[f];
                for (U j = r.first; j < r.end; ++j) {
                    auto& c = best[f][col[j].code];
                    if (col[j].m.n && c.d2 >= 0 && c.reachable(a.x, a.y, w)) c.visit(xy[col[j].m.row], col[j].m.row);
                }
            }
            for (auto a : whole) for (U f = 0; f < nf; ++f) {
                auto r = data[f][a.id];
                const auto* col = blocks[f];
                for (U j = r.first; j < r.end; ++j) {
                    U id = col[j].code;
                    auto& c = best[f][id];
                    if (col[j].m.n && c.d2 >= 0 && c.reachable(a.x, a.y, w))
                        closest(c, keys, v, f, id, r.lo, r.hi, z, a.id, a.x, a.y, w);
                }
            }
            for (U f = 0; f < nf; ++f)
                for (U i = 0; i < sizes[f]; ++i)
                    if (best[f][i].d2 >= 0) sums[f][i].row = best[f][i].row;
            rc = 0;
        } catch (...) {
            rc = -2;
        }
    }
    Py_END_ALLOW_THREADS
    return PyLong_FromLong(rc);
}

// 11. spatial_bins(...) -> int
PyObject* py_spatial_bins(PyObject*, PyObject* args) {
    unsigned int n, z, tx, ty;
    unsigned long long keys_a, order_a, xy_a, codes_a, palette_a, include_a, out_a;
    if (!PyArg_ParseTuple(args, "IKKKKKKIIIK",
                          &n, &keys_a, &order_a, &xy_a, &codes_a, &palette_a, &include_a,
                          &z, &tx, &ty, &out_a)) return nullptr;
    if (z > 14) {
        PyErr_SetString(PyExc_ValueError, "Zoom level must be in 0..14");
        return nullptr;
    }
    const L* keys = as_cptr<L>(keys_a);
    const U* order = as_cptr<U>(order_a);
    const Point* xy = as_cptr<Point>(xy_a);
    const H* codes = as_cptr<H>(codes_a);
    const U* palette = as_cptr<U>(palette_a);
    const B* include = as_cptr<B>(include_a);
    Vertex* out = as_ptr<Vertex>(out_a);
    U used = 0;
    Py_BEGIN_ALLOW_THREADS
    const U shift = 32 - 2 * z;
    double scale = double(1u << z);
    for (U i = 0; i < n;) {
        L bin = keys[i] >> shift;
        U cnt = 0, last = 0;
        double x = 0, y = 0;
        L r = 0, g = 0, b = 0, alpha = 0;
        do {
            U j = i++;
            if (include && !include[j]) continue;
            ++cnt; last = j;
            x += xy[j].x; y += xy[j].y;
            U c = palette[codes[j]];
            r += (c & 255); g += ((c >> 8) & 255); b += ((c >> 16) & 255); alpha += (c >> 24);
        } while (i < n && (keys[i] >> shift) == bin);
        if (!cnt) continue;
        auto mean = [&](L a) { return U((a + (cnt >> 1)) / cnt); };
        auto pos = [&](double a, U off) { return coord(a / cnt * scale - off); };
        out[used++] = {
            pos(x, tx), pos(y, ty),
            mean(r) | (mean(g) << 8) | (mean(b) << 16) | (mean(alpha) << 24),
            cnt,
            cnt == 1 ? order[last] : UINT32_MAX
        };
    }
    Py_END_ALLOW_THREADS
    return PyLong_FromUnsignedLong(used);
}

// 12-14. reorder_points, reorder_codes, refine_mask
PyObject* py_reorder_points(PyObject*, PyObject* args) {
    unsigned int n;
    unsigned long long order_a, in_a, out_a;
    if (!PyArg_ParseTuple(args, "IKKK", &n, &order_a, &in_a, &out_a)) return nullptr;
    const U* order = as_cptr<U>(order_a);
    const Point* in = as_cptr<Point>(in_a);
    Point* out = as_ptr<Point>(out_a);
    Py_BEGIN_ALLOW_THREADS
    for (U i = 0; i < n; ++i) out[i] = in[order[i]];
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

PyObject* py_reorder_codes(PyObject*, PyObject* args) {
    unsigned int n;
    unsigned long long order_a, in_a, out_a;
    if (!PyArg_ParseTuple(args, "IKKK", &n, &order_a, &in_a, &out_a)) return nullptr;
    const U* order = as_cptr<U>(order_a);
    const H* in = as_cptr<H>(in_a);
    H* out = as_ptr<H>(out_a);
    Py_BEGIN_ALLOW_THREADS
    for (U i = 0; i < n; ++i) out[i] = in[order[i]];
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

PyObject* py_refine_mask(PyObject*, PyObject* args) {
    unsigned int n, first;
    unsigned long long values_a, lookup_a, out_a;
    if (!PyArg_ParseTuple(args, "IKKKI", &n, &values_a, &lookup_a, &out_a, &first)) return nullptr;
    const H* values = as_cptr<H>(values_a);
    const B* lookup = as_cptr<B>(lookup_a);
    B* out = as_ptr<B>(out_a);
    Py_BEGIN_ALLOW_THREADS
    if (first) for (U i = 0; i < n; ++i) out[i] = lookup[values[i]];
    else for (U i = 0; i < n; ++i) out[i] &= lookup[values[i]];
    Py_END_ALLOW_THREADS
    Py_RETURN_NONE;
}

// 15. summarize_signatures(...) -> int
PyObject* py_summarize_signatures(PyObject*, PyObject* args) {
    unsigned int n, count, z;
    unsigned long long keys_a, order_a, xy_a, sig_a, ptr_a;
    const char* name_s;
    if (!PyArg_ParseTuple(args, "IKKKKIIKs",
                          &n, &keys_a, &order_a, &xy_a, &sig_a, &count, &z, &ptr_a, &name_s)) return nullptr;
    const L* keys = as_cptr<L>(keys_a);
    const U* order = as_cptr<U>(order_a);
    const Point* xy = as_cptr<Point>(xy_a);
    const H* sig = as_cptr<H>(sig_a);
    Run* ptr = as_ptr<Run>(ptr_a);
    std::string fname(name_s);
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    if (!count || count > 65536 || z > 12 || !n) {
        rc = -1;
    } else {
        try {
            const U bins = 1u << (z * 2);
            FileGuard out(fname.c_str());
            if (!out.f) {
                rc = -2;
            } else {
                std::vector<Sum> work(count), chunk;
                std::vector<U> active;
                U pos = 0, written = 0;
                for (U tile = 0; tile < bins && rc == 0; ++tile) {
                    ptr[tile] = {written, pos};
                    const L end = L(tile + 1) << (48 - 2 * z);
                    for (; pos < n && keys[pos] < end; ++pos) {
                        U g = sig[pos], row = order[pos];
                        if (g >= count || row >= n) { rc = -3; break; }
                        Sum& t = work[g];
                        if (!t.n) { active.push_back(g); t.signature = g; }
                        const double x = xy[row].x, y = xy[row].y;
                        ++t.n; t.x += x; t.y += y; t.a += x * x + y * y;
                    }
                    for (auto g : active) { chunk.push_back(work[g]); work[g] = {}; }
                    written += U(active.size());
                    active.clear();
                    if (rc == 0 && (chunk.size() >= 65536 || tile + 1 == bins)) {
                        if (std::fwrite(chunk.data(), sizeof(Sum), chunk.size(), out.f) != chunk.size())
                            rc = -4;
                        chunk.clear();
                    }
                }
                if (rc == 0) {
                    ptr[bins] = {written, pos};
                    rc = (pos == n && out.finish()) ? 0 : -5;
                }
            }
        } catch (...) {
            rc = -6;
        }
    }
    Py_END_ALLOW_THREADS
    return PyLong_FromLong(rc);
}

// 16. filtered_view(...) -> int
PyObject* py_filtered_view(PyObject*, PyObject* args) {
    unsigned long long xy_a, sorted_a, order_a, keys_a, sig_a, allowed_a, spans_a, runs_a, bounds_a, out_a, pres_a;
    unsigned int ns, level, limit;
    PyObject *values_obj, *sizes_obj;
    if (!PyArg_ParseTuple(args, "KKKKKKIKKIOOKIKK",
                          &xy_a, &sorted_a, &order_a, &keys_a, &sig_a, &allowed_a, &ns,
                          &spans_a, &runs_a, &level, &values_obj, &sizes_obj,
                          &bounds_a, &limit, &out_a, &pres_a)) return nullptr;
    std::vector<unsigned long long> val_addrs;
    std::vector<U> sizes;
    if (!extract_ptrs(values_obj, val_addrs) || !extract_u32s(sizes_obj, sizes)) return nullptr;
    U nf = static_cast<U>(val_addrs.size());
    if (sizes.size() != nf) {
        PyErr_SetString(PyExc_ValueError, "Mismatched field lists in filtered_view");
        return nullptr;
    }
    std::vector<const H*> values(nf);
    for (U f = 0; f < nf; ++f) values[f] = as_cptr<H>(val_addrs[f]);
    const Point* xy = as_cptr<Point>(xy_a);
    const Point* sorted = as_cptr<Point>(sorted_a);
    const U* order = as_cptr<U>(order_a);
    const L* keys = as_cptr<L>(keys_a);
    const H* sig = as_cptr<H>(sig_a);
    const B* allowed = as_cptr<B>(allowed_a);
    const Run* spans = as_cptr<Run>(spans_a);
    const Sum* runs = as_cptr<Sum>(runs_a);
    const Bounds* bounds = as_cptr<Bounds>(bounds_a);
    Moment* out = as_ptr<Moment>(out_a);
    const L* presence = as_cptr<L>(pres_a);
    int rc = 0;
    Py_BEGIN_ALLOW_THREADS
    if (!nf || level > 12 || level < 3 || !ns) {
        rc = -1;
    } else {
        try {
            const U bins = 1u << (level * 2);
            const double side = 1. / double(1u << level);
            const Bounds& b = *bounds;
            Filter v{order, xy, sorted, sig, allowed, values.data()};
            std::vector<Moment> aggregate(ns);
            const U words = bins / 64;
            std::vector<L> whole(words);
            std::vector<U> partial;
            for (U k = 0; k < bins; ++k) {
                const Run a = spans[k], e = spans[k + 1];
                if (a.first == e.first) continue;
                double x = uninterleave(k) * side, y = uninterleave(k >> 1) * side;
                if (b.outside(x, y, side)) continue;
                if (!b.covers(x, y, side)) {
                    auto include = [&](U i) {
                        U g = sig[i];
                        if (!allowed[g]) return;
                        aggregate[g].add(i, v.position(i), 1);
                        partial.push_back(i);
                    };
                    cut(keys, v, b, a.start, e.start, level, k, x, y, side, include);
                    continue;
                }
                whole[k / 64] |= L(1) << (k & 63);
                for (U j = a.first; j < e.first; ++j) {
                    const Sum& t = runs[j];
                    U g = t.signature;
                    if (!allowed[g]) continue;
                    Moment& m = aggregate[g];
                    m.n += t.n; m.x += t.x; m.y += t.y; m.r2 += t.a;
                }
            }
            std::vector<std::vector<Candidate>> best(nf);
            std::vector<Moment*> sums(nf);
            std::vector<std::vector<U>> visible(nf);
            U stride = 0;
            for (U f = 0; f < nf; ++f) {
                Moment* s = out + stride; stride += sizes[f]; sums[f] = s;
                for (U g = 0; g < ns; ++g) if (aggregate[g].n) s[values[f][g]].merge(aggregate[g]);
                std::vector<U> ids;
                for (U id = 0; id < sizes[f]; ++id) if (s[id].n) ids.push_back(id);
                auto ahead = [&](U i, U j) { return s[i].n == s[j].n ? i < j : s[i].n > s[j].n; };
                U width = std::min(limit, U(ids.size()));
                std::partial_sort(ids.begin(), ids.begin() + width, ids.end(), ahead);
                ids.resize(width); visible[f] = ids;
                best[f].resize(sizes[f]);
                for (auto& c : best[f]) c.d2 = -1;
                for (U i = 0; i < width; ++i) {
                    U id = ids[i]; const Moment& m = s[id];
                    best[f][id] = {m.x / m.n, m.y / m.n, std::numeric_limits<double>::infinity(), 0};
                }
            }
            for (U i : partial) {
                Point p = v.position(i);
                for (U f = 0; f < nf; ++f) {
                    auto& c = best[f][values[f][sig[i]]];
                    if (c.d2 >= 0) c.visit(p, order[i]);
                }
            }
            for (U f = 0; f < nf && rc == 0; ++f) {
                const auto& ids = visible[f];
                std::vector<L> masks(ids.size() * words);
                std::vector<L*> table(sizes[f], nullptr);
                for (U j = 0; j < ids.size(); ++j) table[ids[j]] = masks.data() + j * words;
                for (U g = 0; g < ns; ++g) {
                    if (!aggregate[g].n) continue;
                    L* dst = table[values[f][g]]; if (!dst) continue;
                    const L* src = presence + size_t(g) * words;
                    for (U w = 0; w < words; ++w) dst[w] |= src[w];
                }
                for (U id : ids) {
                    auto& c = best[f][id]; const L* members = table[id];
                    U nearest = UINT32_MAX; double d = c.d2;
                    auto visit = [&](U k, double x, double y) {
                        closest(c, keys, v, f, id, spans[k].start, spans[k + 1].start, level, k, x, y, side);
                    };
                    for (int pass = 0; pass < 2; ++pass) {
                        for (U w = 0; w < words; ++w) {
                            L valid = members[w] & whole[w];
                            while (valid) {
                                U k = w * 64 + ctz64(valid); valid &= valid - 1;
                                double x = uninterleave(k) * side, y = uninterleave(k >> 1) * side;
                                if (!pass) {
                                    double dx = c.x - std::clamp(c.x, x, x + side);
                                    double dy = c.y - std::clamp(c.y, y, y + side);
                                    double r = dx * dx + dy * dy;
                                    if (r <= d) { nearest = k; d = r; }
                                } else if (k != nearest && c.reachable(x, y, side)) {
                                    visit(k, x, y);
                                }
                            }
                        }
                        if (!pass && nearest != UINT32_MAX)
                            visit(nearest, uninterleave(nearest) * side, uninterleave(nearest >> 1) * side);
                        if (nearest == UINT32_MAX) break;
                    }
                    if (!std::isfinite(c.d2)) { rc = -2; break; }
                    sums[f][id].row = c.row;
                }
            }
        } catch (...) {
            rc = -3;
        }
    }
    Py_END_ALLOW_THREADS
    return PyLong_FromLong(rc);
}

// 17. filtered_color(...) -> int
PyObject* py_filtered_color(PyObject*, PyObject* args) {
    unsigned long long spans_a, rows_a, allow_a, pal_a, out_a, order_a, sig_a;
    unsigned int z, tx, ty;
    if (!PyArg_ParseTuple(args, "KKKKIIIKKK",
                          &spans_a, &rows_a, &allow_a, &pal_a, &z, &tx, &ty,
                          &out_a, &order_a, &sig_a)) return nullptr;
    if (z > 14) {
        PyErr_SetString(PyExc_ValueError, "Zoom level must be in 0..14");
        return nullptr;
    }
    const Run* spans = as_cptr<Run>(spans_a);
    const Sum* rows = as_cptr<Sum>(rows_a);
    const B* allow = as_cptr<B>(allow_a);
    const U* palette = as_cptr<U>(pal_a);
    Vertex* output = as_ptr<Vertex>(out_a);
    const U* order = as_cptr<U>(order_a);
    const H* sig = as_cptr<H>(sig_a);
    U used = 0;
    Py_BEGIN_ALLOW_THREADS
    const double scale = double(1u << z);
    for (U j = 0; j < 65536; ++j) {
        const Run start = spans[j], end = spans[j + 1];
        U mass = 0; double x = 0, y = 0; L r = 0, g = 0, b = 0;
        for (U i = start.first; i < end.first; ++i) {
            const Sum& q = rows[i]; if (!allow[q.signature]) continue;
            const U n = q.n; mass += n; x += q.x; y += q.y;
            U col = palette[q.signature];
            r += L(col & 255) * n; g += L((col >> 8) & 255) * n; b += L((col >> 16) & 255) * n;
        }
        if (!mass) continue;
        auto mean = [&](L v) { return U((v + (mass >> 1)) / mass); };
        auto pos = [&](double v, U off) { return coord(v / mass * scale - off); };
        U rgba = mean(r) | (mean(g) << 8) | (mean(b) << 16) | 0xff000000u;
        U row = UINT32_MAX;
        if (mass == 1) {
            for (U k = start.start; k < end.start; ++k) if (allow[sig[k]]) { row = order[k]; break; }
        }
        output[used++] = {pos(x, tx), pos(y, ty), rgba, mass, row};
    }
    Py_END_ALLOW_THREADS
    return PyLong_FromUnsignedLong(used);
}

// 18. filter_density(...) -> int
PyObject* py_filter_density(PyObject*, PyObject* args) {
    unsigned long long spans_a, terms_a, sig_a, keys_a, allowed_a, color_a, out_a;
    unsigned int n, z;
    if (!PyArg_ParseTuple(args, "KKKKIIKKK",
                          &spans_a, &terms_a, &sig_a, &keys_a, &n, &z,
                          &allowed_a, &color_a, &out_a)) return nullptr;
    if (z > 14) {
        PyErr_SetString(PyExc_ValueError, "Zoom level must be in 0..14");
        return nullptr;
    }
    const Run* spans = as_cptr<Run>(spans_a);
    const Term* terms = as_cptr<Term>(terms_a);
    const H* sig = as_cptr<H>(sig_a);
    const L* keys = as_cptr<L>(keys_a);
    const B* allowed = as_cptr<B>(allowed_a);
    const U* color = as_cptr<U>(color_a);
    Vertex* output = as_ptr<Vertex>(out_a);
    U used = 0;
    Py_BEGIN_ALLOW_THREADS
    const U shift = 32 - 2 * z;
    auto emit = [&](U bin, U mass, L r, L g, L b) {
        if (!mass) return;
        auto mean = [&](L v) { return U((v + (L(mass) >> 1)) / mass); };
        const U rgba = mean(r) | (mean(g) << 8) | (mean(b) << 16) | 0xff000000u;
        output[used++] = {H(uninterleave(bin) * 256 + 128), H(uninterleave(bin >> 1) * 256 + 128), rgba, mass, UINT32_MAX};
    };
    if (spans) {
        for (U j = 0; j < 65536; ++j) {
            L r = 0, g = 0, b = 0; U mass = 0;
            for (U k = spans[j].first; k < spans[j + 1].first; ++k) {
                const Term& t = terms[k];
                U count = t.n * allowed[t.signature];
                U col = color[t.signature];
                mass += count;
                r += L(col & 255u) * count;
                g += L((col >> 8) & 255u) * count;
                b += L((col >> 16) & 255u) * count;
            }
            emit(j, mass, r, g, b);
        }
    } else {
        U i = 0;
        while (i < n) {
            L bin = keys[i] >> shift, r = 0, g = 0, b = 0; U mass = 0;
            do {
                U code = sig[i++], count = allowed[code], col = color[code];
                mass += count;
                r += L(col & 255u) * count;
                g += L((col >> 8) & 255u) * count;
                b += L((col >> 16) & 255u) * count;
            } while (i < n && (keys[i] >> shift) == bin);
            emit(U(bin) & 65535u, mass, r, g, b);
        }
    }
    Py_END_ALLOW_THREADS
    return PyLong_FromUnsignedLong(used);
}

PyMethodDef OrreryMethods[] = {
    {"build", py_build, METH_VARARGS, "Build 48-bit Morton keys and sorted row order."},
    {"encode", py_encode, METH_VARARGS, "Encode a categorical/RGBA tile."},
    {"encode_numeric", py_encode_numeric, METH_VARARGS, "Encode a continuous numeric tile."},
    {"select_rows", py_select_rows, METH_VARARGS, "Select source rows inside bounds/polygon."},
    {"summarize", py_summarize, METH_VARARGS, "Summarize category counts, moments, and nearest real row."},
    {"rasterize", py_rasterize, METH_VARARGS, "Rasterize density vertices into an RGB tile."},
    {"pack8", py_pack8, METH_VARARGS, "Pack unit-mass vertices into 8-byte point records."},
    {"density", py_density, METH_VARARGS, "Fast Morton-ordered density rasterizer."},
    {"build_views", py_build_views, METH_VARARGS, "Build level-z prefix-sum viewport index files."},
    {"view_stats", py_view_stats, METH_VARARGS, "Query exact viewport statistics from prefix-sum indexes."},
    {"spatial_bins", py_spatial_bins, METH_VARARGS, "Encode macro tile from Morton-aligned arrays."},
    {"reorder_points", py_reorder_points, METH_VARARGS, "Reorder float2 coordinates into Morton order."},
    {"reorder_codes", py_reorder_codes, METH_VARARGS, "Reorder uint16 category codes into Morton order."},
    {"refine_mask", py_refine_mask, METH_VARARGS, "Build or intersect a boolean uint8 row mask."},
    {"summarize_signatures", py_summarize_signatures, METH_VARARGS, "Summarize observed facet signatures per tile."},
    {"filtered_view", py_filtered_view, METH_VARARGS, "Query exact filtered viewport statistics."},
    {"filtered_color", py_filtered_color, METH_VARARGS, "Encode filtered categorical tile from facet summaries."},
    {"filter_density", py_filter_density, METH_VARARGS, "Encode filtered 256x256 density tile."},
    {nullptr, nullptr, 0, nullptr}
};

PyModuleDef orrery_module = {
    PyModuleDef_HEAD_INIT,
    "_native",
    "Native C++17 spatial, rasterization, viewport, and facet kernels for Orrery.",
    -1,
    OrreryMethods,
    nullptr,
    nullptr,
    nullptr,
    nullptr
};

}  // namespace

PyMODINIT_FUNC PyInit__native(void) {
    return PyModule_Create(&orrery_module);
}
