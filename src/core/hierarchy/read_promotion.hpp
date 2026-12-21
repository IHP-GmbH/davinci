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

#pragma once

#include "hierarchy/owner_view.hpp"

namespace davinci::hierarchy {

// A stored read follows promotion. Each previously issued column continues
// to name its original buffer, including exports retained after detach.
struct ReadPromotion {
    TypedSpan x, y;
    CheckedView x_export, y_export;
    bool wide = false;

    void rebind(TypedSpan xs, TypedSpan ys) {
        x = std::move(xs);
        y = std::move(ys);
        x_export = x.view(x.kind(), x.width(), 0, x.length());
        y_export = y.view(y.kind(), y.width(), 0, y.length());
        wide = true;
    }
};

} // namespace davinci::hierarchy
