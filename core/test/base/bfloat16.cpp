// SPDX-FileCopyrightText: 2025 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <bitset>
#include <cmath>
#include <complex>
#include <cstdint>
#include <limits>
#include <string>

#include <gtest/gtest.h>

#include <ginkgo/core/base/bfloat16.hpp>

#include "core/test/base/floating_bit_helper.hpp"


using bfloat16 = gko::bfloat16;
using namespace floating_bit_helper;


TEST(Bfloat16, SizeAndAlign)
{
    ASSERT_EQ(sizeof(bfloat16), sizeof(std::uint16_t));
    ASSERT_EQ(alignof(bfloat16), alignof(std::uint16_t));
}


// clang-format does terrible formatting of string literal concatenation
// clang-format off


TEST(FloatToBFloat16, ConvertsOne)
{
    bfloat16 x = create_from_bits<float>("0" "01111111" "00000000000000000000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "01111111" "0000000"));
}


TEST(FloatToBFloat16, ConvertsZero)
{
    bfloat16 x = create_from_bits<float>("0" "00000000" "00000000000000000000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "00000000" "0000000"));
}


TEST(FloatToBFloat16, ConvertsNegZero)
{
    bfloat16 x = create_from_bits<float>("1" "00000000" "00000000000000000000000");

    ASSERT_EQ(get_bits(x), get_bits("1" "00000000" "0000000"));
}


TEST(FloatToBFloat16, ConvertsInf)
{
    bfloat16 x = create_from_bits<float>("0" "11111111" "00000000000000000000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "11111111" "0000000"));
}


TEST(FloatToBFloat16, ConvertsNegInf)
{
    bfloat16 x = create_from_bits<float>("1" "11111111" "00000000000000000000000");

    ASSERT_EQ(get_bits(x), get_bits("1" "11111111" "0000000"));
}


TEST(FloatToBFloat16, ConvertsNan)
{
    bfloat16 x = create_from_bits<float>("0" "11111111" "00000000000000000000001");

    ASSERT_EQ(get_bits(x), get_bits("0" "11111111" "1111111"));
}


TEST(FloatToBFloat16, ConvertsNegNan)
{
    bfloat16 x = create_from_bits<float>("1" "11111111" "00010000000000000000000");

    ASSERT_EQ(get_bits(x), get_bits("1" "11111111" "1111111"));
}


TEST(FloatToBFloat16, FlushesToZero)
{
    bfloat16 x = create_from_bits<float>("0" "00000000" "00000000000100000001000");

    ASSERT_EQ(get_bits(x), get_bits("0" "00000000" "0000000"));
}


TEST(FloatToBFloat16, FlushesToNegZero)
{
    bfloat16 x = create_from_bits<float>("1" "00000000" "00000000000100000001000");

    ASSERT_EQ(get_bits(x), get_bits("1" "00000000" "0000000"));
}


TEST(FloatToBFloat16, LargestNumberThatConvertsToZero)
{
    bfloat16 x = create_from_bits<float>("0" "00000000" "00000001000000000000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "00000000" "0000000"));
}


TEST(FloatToBFloat16, SmallestNumberThatDoesntConvertToZero)
{
    bfloat16 x = create_from_bits<float>("0" "00000000" "00000001000000000000001");

    ASSERT_EQ(get_bits(x), get_bits("0" "00000000" "0000001"));
}


TEST(FloatToBFloat16, FlushesToInf)
{
    bfloat16 x = create_from_bits<float>("0" "11111110" "11111111111111111111111");

    ASSERT_EQ(get_bits(x), get_bits("0" "11111111" "0000000"));
}


TEST(FloatToBFloat16, FlushesToNegInf)
{
    bfloat16 x = create_from_bits<float>("1" "11111110" "11111111111111111111111");

    ASSERT_EQ(get_bits(x), get_bits("1" "11111111" "0000000"));
}


TEST(FloatToBFloat16, TruncatesSmallNumber)
{
    bfloat16 x = create_from_bits<float>("0" "01110001" "10010000000000010000100");

    ASSERT_EQ(get_bits(x), get_bits("0" "01110001" "1001000"));
}


TEST(FloatToBFloat16, TruncatesLargeNumberRoundToEven)
{
    bfloat16 neg_x = create_from_bits<float>("1" "10001110" "10010111111000010000100");
    bfloat16 neg_x2 = create_from_bits<float>("1" "10001110" "10010101111000010000100");
    bfloat16 x = create_from_bits<float>("0" "10001110"  "10010111111000010000100");
    bfloat16 x2 = create_from_bits<float>("0" "10001110" "10010101111000010000100");
    bfloat16 x3 = create_from_bits<float>("0" "10001110" "10010101000000000000000");
    bfloat16 x4 = create_from_bits<float>("0" "10001110" "10010111000000000000000");

    EXPECT_EQ(get_bits(x), get_bits("0" "10001110" "1001100"));
    EXPECT_EQ(get_bits(x2), get_bits("0" "10001110" "1001011"));
    EXPECT_EQ(get_bits(x3), get_bits("0" "10001110" "1001010"));
    EXPECT_EQ(get_bits(x4), get_bits("0" "10001110" "1001100"));
    EXPECT_EQ(get_bits(neg_x), get_bits("1" "10001110" "1001100"));
    EXPECT_EQ(get_bits(neg_x2), get_bits("1" "10001110" "1001011"));
}


TEST(FloatToBFloat16, ConvertsDenormal)
{
    bfloat16 x = create_from_bits<float>("0" "00000000" "10010010000000000000001");

    ASSERT_EQ(get_bits(x), get_bits("0" "00000000" "1001001"));
}


TEST(FloatToBFloat16, RoundsNegDenormalUpAboveTie)
{
    bfloat16 x = create_from_bits<float>("1" "00000000" "00000011000000000000001");

    ASSERT_EQ(get_bits(x), get_bits("1" "00000000" "0000010"));
}


TEST(FloatToBFloat16, RoundsUpToSmallestNormal)
{
    bfloat16 x = create_from_bits<float>("0" "00000000" "11111111000000000000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "00000001" "0000000"));
}


TEST(DoubleToBFloat16, RoundsUpAboveTie)
{
    bfloat16 x{1.0 + 0x1p-8 + 0x1p-40};

    ASSERT_EQ(get_bits(x), get_bits("0" "01111111" "0000001"));
}


TEST(DoubleToBFloat16, RoundsDownBelowTie)
{
    bfloat16 x{1.0 + 0x1p-7 + 0x1p-8 - 0x1p-40};

    ASSERT_EQ(get_bits(x), get_bits("0" "01111111" "0000001"));
}


TEST(DoubleToBFloat16, RoundsDownToLargestNumber)
{
    bfloat16 x{0x1.ffp127 - 0x1p90};

    ASSERT_EQ(get_bits(x), get_bits("0" "11111110" "1111111"));
}


TEST(DoubleToBFloat16, FlushesToInf)
{
    bfloat16 x{1e300};

    ASSERT_EQ(get_bits(x), get_bits("0" "11111111" "0000000"));
}


TEST(DoubleToBFloat16, FlushesToNegInf)
{
    bfloat16 x{-1e300};

    ASSERT_EQ(get_bits(x), get_bits("1" "11111111" "0000000"));
}


TEST(DoubleToBFloat16, FlushesToZero)
{
    bfloat16 x{1e-300};

    ASSERT_EQ(get_bits(x), get_bits("0" "00000000" "0000000"));
}


TEST(DoubleToBFloat16, FlushesToNegZero)
{
    bfloat16 x{-1e-300};

    ASSERT_EQ(get_bits(x), get_bits("1" "00000000" "0000000"));
}


TEST(DoubleToBFloat16, ConvertsNan)
{
    bfloat16 x{std::numeric_limits<double>::quiet_NaN()};

    ASSERT_EQ(get_bits(x), get_bits("0" "11111111" "1111111"));
}


TEST(Bfloat16ToFloat, ConvertsOne)
{
    float x = create_from_bits<bfloat16>("0" "01111111" "0000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "01111111" "00000000000000000000000"));
}


TEST(Bfloat16ToFloat, ConvertsZero)
{
    float x = create_from_bits<bfloat16>("0" "00000000" "0000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "00000000" "00000000000000000000000"));
}


TEST(Bfloat16ToFloat, ConvertsNegZero)
{
    float x = create_from_bits<bfloat16>("1" "00000000" "0000000");

    ASSERT_EQ(get_bits(x), get_bits("1" "00000000" "00000000000000000000000"));
}


TEST(Bfloat16ToFloat, ConvertsInf)
{
    float x = create_from_bits<bfloat16>("0" "11111111" "0000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "11111111" "00000000000000000000000"));
}


TEST(Bfloat16ToFloat, ConvertsNegInf)
{
    float x = create_from_bits<bfloat16>("1" "11111111" "0000000");

    ASSERT_EQ(get_bits(x), get_bits("1" "11111111" "00000000000000000000000"));
}


TEST(Bfloat16ToFloat, ConvertsNan)
{
    float x = create_from_bits<bfloat16>("0" "11111111" "0001001");

    ASSERT_EQ(get_bits(x), get_bits("0" "11111111" "11111111111111111111111"));
}


TEST(Bfloat16ToFloat, ConvertsNegNan)
{
    float x = create_from_bits<bfloat16>("1" "11111111" "0000001");

    ASSERT_EQ(get_bits(x), get_bits("1" "11111111" "11111111111111111111111"));
}


TEST(Bfloat16ToFloat, ExtendsSmallNumber)
{
    float x = create_from_bits<bfloat16>("0" "01110001" "1000010");

    ASSERT_EQ(get_bits(x), get_bits("0" "01110001" "10000100000000000000000"));
}


TEST(Bfloat16ToFloat, ExtendsLargeNumber)
{
    float x = create_from_bits<bfloat16>("1" "10001110" "1001001");

    ASSERT_EQ(get_bits(x), get_bits("1" "10001110" "10010010000000000000000"));
}


TEST(Bfloat16ToFloat, ExtendsDenormal)
{
    float x = create_from_bits<bfloat16>("0" "00000000" "1000010");

    ASSERT_EQ(get_bits(x), get_bits("0" "00000000" "10000100000000000000000"));
}


TEST(Bfloat16ToFloat, ExtendsNegDenormal)
{
    float x = create_from_bits<bfloat16>("1" "00000000" "0000001");

    ASSERT_EQ(get_bits(x), get_bits("1" "00000000" "00000010000000000000000"));
}


// clang-format on


TEST(Bfloat16ToFloat, RoundTripsAllValues)
{
    for (std::uint32_t i = 0; i < 0x10000; ++i) {
        const auto bits = static_cast<std::uint16_t>(i);
        const bool is_nan = (bits & 0x7f80) == 0x7f80 && (bits & 0x007f) != 0;
        // NaNs come back with all significand bits set
        const auto expected =
            is_nan ? static_cast<std::uint16_t>(bits | 0x7fff) : bits;

        const bfloat16 x{static_cast<float>(bfloat16::create_from_bits(bits))};

        ASSERT_EQ(get_bits(x), std::bitset<16>(expected));
    }
}


TEST(FloatToBFloat16, RoundsAtEveryMidpoint)
{
    // a float with low bits 0x8000 lies halfway between neighboring bfloat16
    // (or the largest one and infinity) and rounds to the even one, the floats
    // next to it to the closer one
    for (std::uint32_t bits = 0; bits <= 0x7f7f; ++bits) {
        const auto next = bits + 1;
        const auto even = (bits & 1) ? next : bits;
        const auto mid = (bits << 16) | 0x8000;
        for (std::uint32_t sign : {0x0000, 0x8000}) {
            const auto float_sign = sign << 16;

            const bfloat16 below{
                create_from_bits<float>(float_sign | (mid - 1))};
            const bfloat16 at{create_from_bits<float>(float_sign | mid)};
            const bfloat16 above{
                create_from_bits<float>(float_sign | (mid + 1))};

            ASSERT_EQ(get_bits(below), std::bitset<16>(sign | bits));
            ASSERT_EQ(get_bits(at), std::bitset<16>(sign | even));
            ASSERT_EQ(get_bits(above), std::bitset<16>(sign | next));
        }
    }
}


TEST(DoubleToBFloat16, RoundsAtEveryMidpoint)
{
    // as for float, but the values next to a midpoint are closer to it than
    // float precision
    for (std::uint32_t bits = 0; bits <= 0x7f7f; ++bits) {
        const auto next = bits + 1;
        const auto even = (bits & 1) ? next : bits;
        const auto mid =
            static_cast<double>(create_from_bits<float>((bits << 16) | 0x8000));
        for (std::uint32_t sign : {0x0000, 0x8000}) {
            const double factor = sign ? -1 : 1;

            const bfloat16 below{factor * std::nextafter(mid, 0.0)};
            const bfloat16 at{factor * mid};
            const bfloat16 above{
                factor *
                std::nextafter(mid, std::numeric_limits<double>::infinity())};

            ASSERT_EQ(get_bits(below), std::bitset<16>(sign | bits));
            ASSERT_EQ(get_bits(at), std::bitset<16>(sign | even));
            ASSERT_EQ(get_bits(above), std::bitset<16>(sign | next));
        }
    }
}
