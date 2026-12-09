// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#ifndef GKO_CORE_BASE_SCALED_ARITHMETIC_HPP_
#define GKO_CORE_BASE_SCALED_ARITHMETIC_HPP_


#include <cmath>
#include <type_traits>

#if defined(GKO_COMPILING_DPCPP)
#include <sycl/sycl.hpp>
#endif

#include <ginkgo/core/base/math.hpp>


namespace gko {
namespace detail {


// Apply two real scaling factors without rounding their product outside the
// normal range. Complex matrix entries are scaled component by component so
// that a small component is not lost when the other component is normalized.
// General complex factors retain the existing complex arithmetic.
template <typename ValueType>
GKO_ATTRIBUTES GKO_INLINE ValueType scale_by_product(ValueType value,
                                                     ValueType row_scale,
                                                     ValueType col_scale,
                                                     bool inverse)
{
    using real_type = remove_complex<ValueType>;
    using arithmetic_type =
        std::conditional_t<(sizeof(real_type) < sizeof(float)), float,
                           real_type>;
    if constexpr (is_complex<ValueType>()) {
        if (static_cast<arithmetic_type>(row_scale.imag()) == 0 &&
            static_cast<arithmetic_type>(col_scale.imag()) == 0 &&
            is_finite(static_cast<arithmetic_type>(value.real())) &&
            is_finite(static_cast<arithmetic_type>(value.imag())) &&
            is_finite(static_cast<arithmetic_type>(row_scale.real())) &&
            is_finite(static_cast<arithmetic_type>(col_scale.real())) &&
            row_scale.real() != real_type{} &&
            col_scale.real() != real_type{}) {
            return ValueType{scale_by_product(value.real(), row_scale.real(),
                                              col_scale.real(), inverse),
                             scale_by_product(value.imag(), row_scale.real(),
                                              col_scale.real(), inverse)};
        }
        const auto product = row_scale * col_scale;
        return inverse ? value / product : value * product;
    } else {
        const auto a = static_cast<arithmetic_type>(value);
        const auto r = static_cast<arithmetic_type>(row_scale);
        const auto c = static_cast<arithmetic_type>(col_scale);
        // Both factors in this interval guarantee a normal, finite product.
        // Check before multiplying, so the fast path does not raise a spurious
        // overflow/underflow exception for a representable final result.
        constexpr auto lower = static_cast<arithmetic_type>(
            std::is_same<arithmetic_type, float>::value ? 0x1p-63 : 0x1p-511);
        constexpr auto upper = arithmetic_type{1} / lower;
        if (abs(r) >= lower && abs(r) <= upper && abs(c) >= lower &&
            abs(c) <= upper) {
            const auto product = r * c;
            return static_cast<ValueType>(inverse ? a / product : a * product);
        }
        if (!is_finite(a) || !is_finite(r) || !is_finite(c) || r == 0 ||
            c == 0) {
            return static_cast<ValueType>(inverse ? a / (r * c) : a * (r * c));
        }
#if defined(GKO_COMPILING_DPCPP)
        using sycl::frexp;
        using sycl::ldexp;
#else
        using std::frexp;
        using std::ldexp;
#endif
        // Float mantissas need wider intermediates: rounding their product to
        // float can overflow a finite result when its exponent is restored.
        using fallback_type =
            std::conditional_t<std::is_same<real_type, float>::value, double,
                               arithmetic_type>;
        int a_exponent;
        int row_exponent;
        int col_exponent;
        const auto a_mantissa =
            frexp(static_cast<fallback_type>(a), &a_exponent);
        const auto row_mantissa =
            frexp(static_cast<fallback_type>(r), &row_exponent);
        const auto col_mantissa =
            frexp(static_cast<fallback_type>(c), &col_exponent);
        const auto mantissa = inverse
                                  ? a_mantissa / (row_mantissa * col_mantissa)
                                  : a_mantissa * row_mantissa * col_mantissa;
        const auto exponent =
            a_exponent + (inverse ? -row_exponent - col_exponent
                                  : row_exponent + col_exponent);
        return static_cast<ValueType>(ldexp(mantissa, exponent));
    }
}


}  // namespace detail
}  // namespace gko


#endif  // GKO_CORE_BASE_SCALED_ARITHMETIC_HPP_
