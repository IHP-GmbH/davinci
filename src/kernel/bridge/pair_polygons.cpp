/*
 * Davinci
 * Copyright (C) 2026  Davinci Authors
 *
 * This program is free software: you can redistribute it and/or modify
 * it under the terms of the GNU General Public License as published by
 * the Free Software Foundation, either version 3 of the License, or
 * (at your option) any later version.
 *
 * This program is distributed in the hope that it will be useful,
 * but WITHOUT ANY WARRANTY; without even the implied warranty of
 * MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
 * GNU General Public License for more details.
 *
 * You should have received a copy of the GNU General Public License
 * along with this program.  If not, see <http://www.gnu.org/licenses/>.
 */

#include "bridge/pair_polygons.hpp"

#include <cmath>
#include <cstdlib>

#include <omp.h>

namespace davinci::bridge {

namespace {

// The window the rounding's products are proven inside, and its largest enlargement.
constexpr int64_t kCoordBound = int64_t{1} << 29;
constexpr int64_t kMaxEnlargement = int64_t{1} << 30;
// The hull walks' visit counts (the count pass, then the copy pass).
constexpr int kCountVisits = 7;
constexpr int kCopyVisits = 9;
// Below this many pairs one thread does the work.
constexpr size_t kSerialPairs = 4096;

// TWO'S-COMPLEMENT int64 ARITHMETIC, wrapping as release 1.2.0's int64 columns did.
inline int64_t wmul(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) * static_cast<uint64_t>(b));
}
inline int64_t wadd(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) + static_cast<uint64_t>(b));
}
inline int64_t wsub(int64_t a, int64_t b) {
    return static_cast<int64_t>(static_cast<uint64_t>(a) - static_cast<uint64_t>(b));
}
inline int64_t sign_of(int64_t v) { return (v > 0) - (v < 0); }

struct Pt {
    int64_t x;
    int64_t y;
};

inline bool same(const Pt& p, const Pt& q) { return p.x == q.x && p.y == q.y; }

inline int64_t cross(int64_t ax, int64_t ay, int64_t bx, int64_t by) {
    return wsub(wmul(ax, by), wmul(ay, bx));
}
inline int64_t dot(int64_t ax, int64_t ay, int64_t bx, int64_t by) {
    return wadd(wmul(ax, bx), wmul(ay, by));
}

// `pcurr` on the line through its neighbours and strictly between them.
inline bool between(const Pt& plast, const Pt& pcurr, const Pt& pnext) {
    const int64_t ax = wsub(plast.x, pcurr.x), ay = wsub(plast.y, pcurr.y);
    const int64_t bx = wsub(pnext.x, pcurr.x), by = wsub(pnext.y, pcurr.y);
    return cross(ax, ay, bx, by) == 0 && dot(ax, ay, bx, by) < 0;
}

// The point order, y then x.
inline bool lower(const Pt& p, const Pt& q) { return p.y < q.y || (p.y == q.y && p.x < q.x); }

// The one-int64 point key, y * 2^31 + x (release 1.2.0's).
inline int64_t key(const Pt& p) { return wadd(wmul(p.y, int64_t{1} << 31), p.x); }

// floor(sqrt(v)) for 0 <= v < 2^62, exactly.
int64_t isqrt(int64_t v) {
    if (v <= 0) {
        return 0;
    }
    auto r = static_cast<int64_t>(std::sqrt(static_cast<long double>(v)));
    while (r > 0 && static_cast<__int128>(r) * r > v) {
        --r;
    }
    while (static_cast<__int128>(r + 1) * (r + 1) <= v) {
        ++r;
    }
    return r;
}

// round_half_away(q / sqrt(r2)), exactly; `root` is floor(sqrt(r2)), r2 > 0.
int64_t round_ratio(int64_t q, int64_t r2, int64_t root) {
    const int64_t two = 2 * std::llabs(q);
    int64_t m;
    if (root * root == r2) {
        m = two / root;
    } else {
        int64_t lo = two / (root + 1);
        int64_t hi = two / root;
        // the largest m in [lo, hi] with m^2 r2 <= two^2
        const unsigned __int128 target = static_cast<unsigned __int128>(two) * two;
        while (lo < hi) {
            const int64_t mid = lo + (hi - lo + 1) / 2;
            const unsigned __int128 probe =
                static_cast<unsigned __int128>(mid) * mid * static_cast<unsigned __int128>(r2);
            if (probe <= target) {
                lo = mid;
            } else {
                hi = mid - 1;
            }
        }
        m = lo;
    }
    return sign_of(q) * ((m + 1) / 2);
}

struct Edge {
    int64_t x1, y1, x2, y2;
};

// One non-degenerate edge extended by e at both ends and shifted e to its left.
Edge extended_shifted(const Edge& d, int64_t e) {
    const int64_t dx = d.x2 - d.x1, dy = d.y2 - d.y1;
    const int64_t r2 = dx * dx + dy * dy;
    const int64_t root = isqrt(r2);
    const int64_t s = e > 0 ? 1 : sign_of(r2 - 4 * e * e);
    return Edge{d.x1 + round_ratio((-dx - s * dy) * e, r2, root),
                d.y1 + round_ratio((-dy + s * dx) * e, r2, root),
                d.x2 + round_ratio((dx - s * dy) * e, r2, root),
                d.y2 + round_ratio((dy + s * dx) * e, r2, root)};
}

// EdgePair::normalized: antiparallel, clockwise, the zero-area fallback applied.
void normalize(Edge& f, Edge& s) {
    int64_t a1 = cross(f.x2 - s.x2, f.y2 - s.y2, f.x1 - s.x1, f.y1 - s.y1);
    const int64_t a2 = cross(f.x1 - s.x2, f.y1 - s.y2, f.x2 - s.x1, f.y2 - s.y1);
    auto turn = [](Edge& d) {
        Edge t{d.x2, d.y2, d.x1, d.y1};
        d = t;
    };
    if (std::llabs(a2) > std::llabs(a1)) {
        turn(f);
        a1 = a2;
    }
    bool both = a1 < 0;
    const bool zero = a1 == 0;
    if (zero && dot(f.x2 - f.x1, f.y2 - f.y1, s.x2 - s.x1, s.y2 - s.y1) > 0) {
        turn(f);
    }
    const bool left =
        sign_of(cross(f.x2 - f.x1, f.y2 - f.y1, s.x1 - f.x1, s.y1 - f.y1)) > 0 ||
        sign_of(cross(s.x2 - s.x1, s.y2 - s.y1, f.x1 - s.x1, f.y1 - s.y1)) > 0;
    both = both || (zero && left);
    if (both) {
        turn(f);
        turn(s);
    }
}

// The hull's four points: e1.p1, e1.p2, e2.p1, e2.p2.
void four_points(const Edge& f, const Edge& s, int64_t e, Pt pts[4]) {
    if (e == 0) {
        pts[0] = {f.x1, f.y1};
        pts[1] = {f.x2, f.y2};
        pts[2] = {s.x1, s.y1};
        pts[3] = {s.x2, s.y2};
        return;
    }
    const bool fdeg = f.x1 == f.x2 && f.y1 == f.y2;
    const bool sdeg = s.x1 == s.x2 && s.y1 == s.y2;
    if (fdeg && sdeg) {
        // the two-point pair: a box around one point, a strip between two
        const bool one = f.x1 == s.x1 && f.y1 == s.y1;
        const int64_t ae = std::llabs(e);
        if (one) {
            pts[0] = {f.x1 - e, f.y1 + ae};
            pts[1] = {s.x1 + e, s.y1 + ae};
            pts[2] = {s.x1 + e, s.y1 - ae};
            pts[3] = {f.x1 - e, f.y1 - ae};
            return;
        }
        const int64_t dx = s.x1 - f.x1, dy = s.y1 - f.y1;
        const int64_t r2 = dx * dx + dy * dy;
        const int64_t root = isqrt(r2);
        const int64_t shx = round_ratio(-dy * e, r2, root);
        const int64_t shy = round_ratio(dx * e, r2, root);
        pts[0] = {f.x1 + shx, f.y1 + shy};
        pts[1] = {s.x1 + shx, s.y1 + shy};
        pts[2] = {s.x1 - shx, s.y1 - shy};
        pts[3] = {f.x1 - shx, f.y1 - shy};
        return;
    }
    const Edge e1 = fdeg ? f : extended_shifted(f, e);
    const Edge e2 = sdeg ? s : extended_shifted(s, e);
    pts[0] = {e1.x1, e1.y1};
    pts[1] = {e1.x2, e1.y2};
    pts[2] = {e2.x1, e2.y1};
    pts[3] = {e2.x2, e2.y2};
}

// Clockwise, else reversed after the first point (a zero-area ring too).
void wound(Pt out[4], int size) {
    int64_t area2 = 0;
    for (int i = 0; i < size; ++i) {
        const Pt& q = out[i + 1 < size ? i + 1 : 0];
        area2 = wadd(area2, wsub(wmul(out[i].x, q.y), wmul(q.x, out[i].y)));
    }
    if (area2 >= 0) {
        Pt turned[4] = {out[0], out[1], out[2], out[3]};
        for (int i = 1; i < size; ++i) {
            turned[i] = out[size - i];
        }
        for (int i = 1; i < size; ++i) {
            out[i] = turned[i];
        }
    }
}

// Four distinct points, none strictly between its neighbours: the walks keep all four.
bool generic(const Pt pts[4]) {
    int64_t k[4];
    for (int i = 0; i < 4; ++i) {
        k[i] = key(pts[i]);
    }
    for (int i = 0; i < 4; ++i) {
        if (k[i] == k[(i + 1) % 4] || k[i] == k[(i + 2) % 4]) {
            return false;
        }
        if (between(pts[(i + 3) % 4], pts[i], pts[(i + 1) % 4])) {
            return false;
        }
    }
    return true;
}

// The hull compression of four points into `out`; returns the ring's size, 0 when dropped,
// -1 when a walk did not settle in its visit count.
int compress(const Pt pts[4], Pt out[4]) {
    if (generic(pts)) {
        int pos = 0;
        for (int i = 1; i < 4; ++i) {
            if (key(pts[i]) < key(pts[pos])) {
                pos = i;
            }
        }
        for (int j = 0; j < 4; ++j) {
            out[j] = pts[(pos + j) % 4];
        }
        wound(out, 4);
        return 4;
    }
    // THE COUNT PASS.
    const bool eq1 = same(pts[1], pts[0]);
    const bool eq2 = eq1 && same(pts[2], pts[0]);
    Pt plast = pts[0];
    Pt pcurr = eq1 ? pts[2] : pts[1];
    int64_t pp = eq1 ? 2 : 1;
    int64_t p = pp + 1;
    int64_t n = 0;
    int64_t pstop = -1;
    bool one_round = false;
    bool done = eq2;
    bool empty = eq2;
    Pt pmin = pts[0];
    int64_t min_pos = 0;
    bool min_set = false;
    for (int v = 0; v < kCountVisits; ++v) {
        if (done) {
            break;
        }
        const Pt pnext = pts[p % 4];
        const bool skip = same(pcurr, plast) || same(pcurr, pnext) || between(plast, pcurr, pnext);
        const bool kept = !skip;
        const bool closing = kept && one_round && pp == pstop;
        const bool count = kept && !closing;
        if (count && !one_round && pstop < 0) {
            pstop = pp;
        }
        if (count) {
            ++n;
            if (!min_set || lower(pcurr, pmin)) {
                pmin = pcurr;
                min_pos = pp;
            }
            min_set = true;
            plast = pcurr;
        }
        if (closing) {
            done = true;
            continue;
        }
        pcurr = pnext;
        pp = p % 4;
        p = (p + 1) % 4;
        if (pp == 0) {
            if (one_round) {
                empty = true;
                done = true;
            }
            one_round = true;
        }
    }
    if (!done) {
        return -1;
    }
    if (empty || n < 3) {
        return 0;
    }
    // THE COPY PASS, from the lowest kept point.
    const int64_t m_size = n;
    int64_t q = min_pos % 4;
    plast = pts[q];
    out[0] = plast;
    q = (q + 1) % 4;
    pcurr = pts[q];
    q = (q + 1) % 4;
    int64_t kept_count = 1;
    bool closed = false;
    for (int v = 0; v < kCopyVisits && !closed; ++v) {
        const Pt pnext = pts[q];
        const bool skip = same(pcurr, plast) || same(pcurr, pnext) || between(plast, pcurr, pnext);
        if (!skip) {
            if (kept_count == m_size) {
                closed = true;
                break;
            }
            out[kept_count] = pcurr;
            ++kept_count;
            plast = pcurr;
        }
        pcurr = pnext;
        q = (q + 1) % 4;
    }
    if (!closed) {
        return -1;
    }
    wound(out, static_cast<int>(m_size));
    return static_cast<int>(m_size);
}

// One pair's ring: its size (0 dropped, -1 unsettled) and its points in `out`.
int pair_ring(const int64_t* const cols[8], size_t i, int64_t e, Pt out[4]) {
    Edge f{cols[0][i], cols[1][i], cols[2][i], cols[3][i]};
    Edge s{cols[4][i], cols[5][i], cols[6][i], cols[7][i]};
    normalize(f, s);
    Pt pts[4];
    four_points(f, s, e, pts);
    return compress(pts, out);
}

}  // namespace

bool pair_polygons(const int64_t* const cols[8], size_t count, int64_t e,
                   std::vector<int64_t>& x, std::vector<int64_t>& y,
                   std::vector<int64_t>& sizes, std::vector<uint8_t>& keep) {
    if (e > kMaxEnlargement || e < -kMaxEnlargement) {
        return false;
    }
    for (int c = 0; c < 8; ++c) {
        for (size_t i = 0; i < count; ++i) {
            if (cols[c][i] > kCoordBound || cols[c][i] < -kCoordBound) {
                return false;
            }
        }
    }
    // PASS ONE: every pair's ring size, so the answer can be written in pair order.
    std::vector<int8_t> size_of(count);
    bool settled = true;
    const int threads = count < kSerialPairs ? 1 : omp_get_max_threads();
#pragma omp parallel for num_threads(threads) schedule(static) reduction(&& : settled)
    for (int64_t i = 0; i < static_cast<int64_t>(count); ++i) {
        Pt out[4];
        const int k = pair_ring(cols, static_cast<size_t>(i), e, out);
        size_of[static_cast<size_t>(i)] = static_cast<int8_t>(k);
        settled = settled && k >= 0;
    }
    if (!settled) {
        return false;
    }
    keep.assign(count, 0);
    sizes.clear();
    std::vector<int64_t> start(count, 0);
    int64_t total = 0;
    for (size_t i = 0; i < count; ++i) {
        start[i] = total;
        if (size_of[i] > 0) {
            keep[i] = 1;
            sizes.push_back(size_of[i]);
            total += size_of[i];
        }
    }
    x.assign(static_cast<size_t>(total), 0);
    y.assign(static_cast<size_t>(total), 0);
    // PASS TWO: the rings, written at their offsets.
#pragma omp parallel for num_threads(threads) schedule(static)
    for (int64_t i = 0; i < static_cast<int64_t>(count); ++i) {
        const size_t r = static_cast<size_t>(i);
        if (size_of[r] <= 0) {
            continue;
        }
        Pt out[4];
        const int k = pair_ring(cols, r, e, out);
        for (int j = 0; j < k; ++j) {
            x[static_cast<size_t>(start[r]) + j] = out[j].x;
            y[static_cast<size_t>(start[r]) + j] = out[j].y;
        }
    }
    return true;
}

}  // namespace davinci::bridge
