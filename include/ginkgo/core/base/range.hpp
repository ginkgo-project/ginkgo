// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_PUBLIC_CORE_BASE_RANGE_HPP_
#define GKO_PUBLIC_CORE_BASE_RANGE_HPP_


#include <ginkgo/core/base/types.hpp>


namespace gko {


/**
 * A span is a lightweight structure used to select a contiguous set of rows or
 * columns, e.g. to create submatrices.
 *
 * A `span s` represents a contiguous set of indexes in one dimension, starting
 * on index `s.begin` (inclusive) and ending at index `s.end` (exclusive). A
 * span is only valid if its starting index is smaller than its ending index.
 *
 * Spans can be compared using the `==` and `!=` operators. Two spans are
 * identical if both their `begin` and `end` values are identical.
 *
 * Spans also have two distinct partial orders defined on them:
 * 1.  `x < y` (`y > x`) if and only if `x.end < y.begin`
 * 2.  `x <= y` (`y >= x`) if and only if `x.end <= y.begin`
 *
 * Note that the orders are in fact partial - there are spans `x` and `y` for
 * which none of the following inequalities holds:
 *     `x < y`, `x > y`, `x == y`, `x <= y`, `x >= y`.
 * An example are spans `span{0, 2}` and `span{1, 3}`.
 *
 * In addition, `<=` is a distinct order from `<`, and not just an extension
 * of the strict order to its weak equivalent. Thus, `x <= y` is not equivalent
 * to `x < y || x == y`.
 *
 */
struct span {
    /**
     * Creates a span representing a point `point`.
     *
     * The `begin` of this span is set to `point`, and the `end` to `point + 1`.
     *
     * @param point  the point which the span represents
     */
    GKO_ATTRIBUTES constexpr span(size_type point) noexcept
        : span{point, point + 1}
    {}

    /**
     * Creates a span.
     *
     * @param begin  the beginning of the span
     * @param end  the end of the span
     */
    GKO_ATTRIBUTES constexpr span(size_type begin, size_type end) noexcept
        : begin{begin}, end{end}
    {}

    /**
     * Checks if a span is valid.
     *
     * @return true if and only if `this->begin <= this->end`
     */
    GKO_ATTRIBUTES constexpr bool is_valid() const { return begin <= end; }

    /**
     * Returns the length of a span.
     *
     * @return `this->end - this->begin`
     */
    GKO_ATTRIBUTES constexpr size_type length() const { return end - begin; }

    /**
     * Beginning of the span.
     */
    const size_type begin;

    /**
     * End of the span.
     */
    const size_type end;
};


GKO_ATTRIBUTES GKO_INLINE constexpr bool operator<(const span& first,
                                                   const span& second)
{
    return first.end < second.begin;
}


GKO_ATTRIBUTES GKO_INLINE constexpr bool operator<=(const span& first,
                                                    const span& second)
{
    return first.end <= second.begin;
}


GKO_ATTRIBUTES GKO_INLINE constexpr bool operator>(const span& first,
                                                   const span& second)
{
    return second < first;
}


GKO_ATTRIBUTES GKO_INLINE constexpr bool operator>=(const span& first,
                                                    const span& second)
{
    return second <= first;
}


GKO_ATTRIBUTES GKO_INLINE constexpr bool operator==(const span& first,
                                                    const span& second)
{
    return first.begin == second.begin && first.end == second.end;
}


GKO_ATTRIBUTES GKO_INLINE constexpr bool operator!=(const span& first,
                                                    const span& second)
{
    return !(first == second);
}

/**
 * Same as span, except that it only represents a range of _local_ rows/columns,
 * and that it is copyable/moveable
 */
struct local_span {
    constexpr local_span(size_type point) noexcept
        : local_span{point, point + 1}
    {}

    constexpr local_span(size_type begin, size_type end) noexcept
        : begin{begin}, end{end}
    {}

    constexpr operator span() const { return {begin, end}; }

    constexpr local_span(const span& s) noexcept : local_span(s.begin, s.end) {}

    constexpr bool is_valid() const { return begin <= end; }

    constexpr size_type length() const { return end - begin; }

    size_type begin;
    size_type end;
};


}  // namespace gko


#endif  // GKO_PUBLIC_CORE_BASE_RANGE_HPP_
