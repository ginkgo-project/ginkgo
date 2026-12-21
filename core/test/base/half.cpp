// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <cmath>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

#include <ginkgo/core/base/half.hpp>

#include "core/test/base/floating_bit_helper.hpp"


using half = gko::half;
using namespace floating_bit_helper;


TEST(Half, SizeAndAlign)
{
    ASSERT_EQ(sizeof(half), sizeof(std::uint16_t));
    ASSERT_EQ(alignof(half), alignof(std::uint16_t));
}

// clang-format does terrible formatting of string literal concatenation
// clang-format off


TEST(FloatToHalf, ConvertsOne)
{
    half x = create_from_bits<float>("0" "01111111" "00000000000000000000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "01111" "0000000000"));
}


TEST(FloatToHalf, ConvertsZero)
{
    half x = create_from_bits<float>("0" "00000000" "00000000000000000000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "00000" "0000000000"));
}


TEST(FloatToHalf, ConvertsNegZero)
{
    half x = create_from_bits<float>("1" "00000000" "00000000000000000000000");

    ASSERT_EQ(get_bits(x), get_bits("1" "00000" "0000000000"));
}


TEST(FloatToHalf, ConvertsInf)
{
    half x = create_from_bits<float>("0" "11111111" "00000000000000000000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "11111" "0000000000"));
}


TEST(FloatToHalf, ConvertsNegInf)
{
    half x = create_from_bits<float>("1" "11111111" "00000000000000000000000");

    ASSERT_EQ(get_bits(x), get_bits("1" "11111" "0000000000"));
}


TEST(FloatToHalf, ConvertsNan)
{
    half x = create_from_bits<float>("0" "11111111" "00000000000000000000001");

    ASSERT_EQ(get_bits(x), get_bits("0" "11111" "1111111111"));
}


TEST(FloatToHalf, ConvertsNegNan)
{
    half x = create_from_bits<float>("1" "11111111" "00010000000000000000000");

    ASSERT_EQ(get_bits(x), get_bits("1" "11111" "1111111111"));
}


TEST(FloatToHalf, FlushesToZero)
{
    half x = create_from_bits<float>("0" "00000111" "00010001000100000001000");

    ASSERT_EQ(get_bits(x), get_bits("0" "00000" "0000000000"));
}


TEST(FloatToHalf, FlushesToNegZero)
{
    half x = create_from_bits<float>("1" "00000010" "00010001000100000001000");

    ASSERT_EQ(get_bits(x), get_bits("1" "00000" "0000000000"));
}


TEST(FloatToHalf, FlushesDenormalToNegZero)
{
    half x = create_from_bits<float>("1" "00000000" "10010000000000010000100");

    ASSERT_EQ(get_bits(x), get_bits("1" "00000" "0000000000"));
}


TEST(FloatToHalf, FlushesToInf)
{
    half x = create_from_bits<float>("0" "10100000" "10010000000000010000100");

    ASSERT_EQ(get_bits(x), get_bits("0" "11111" "0000000000"));
}


TEST(FloatToHalf, FlushesToNegInf)
{
    half x = create_from_bits<float>("1" "11000000" "10010000000000010000100");

    ASSERT_EQ(get_bits(x), get_bits("1" "11111" "0000000000"));
}


TEST(FloatToHalf, FlushesToNegInfNotNan)
{
    half x = create_from_bits<float>("1" "10001111" "10000000000000000000001");

    ASSERT_EQ(get_bits(x), get_bits("1" "11111" "0000000000"));
}


TEST(FloatToHalf, RoundsUpToInf)
{
    half x = create_from_bits<float>("0" "10001110" "11111111111000000000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "11111" "0000000000"));
}


TEST(FloatToHalf, RoundsUpToNegInf)
{
    half x = create_from_bits<float>("1" "10001110" "11111111111000000000000");

    ASSERT_EQ(get_bits(x), get_bits("1" "11111" "0000000000"));
}


TEST(FloatToHalf, RoundsDownToLargestNumber)
{
    half x = create_from_bits<float>("0" "10001110" "11111111110111111111111");

    ASSERT_EQ(get_bits(x), get_bits("0" "11110" "1111111111"));
}


TEST(FloatToHalf, RoundsDownToLargestNegNumber)
{
    half x = create_from_bits<float>("1" "10001110" "11111111110111111111111");

    ASSERT_EQ(get_bits(x), get_bits("1" "11110" "1111111111"));
}


TEST(FloatToHalf, TruncatesSmallNumber)
{
    half x = create_from_bits<float>("0" "01110001" "10010000000000010000100");

    ASSERT_EQ(get_bits(x), get_bits("0" "00001" "1001000000"));
}


TEST(FloatToHalf, TruncatesLargeNumberRoundToEven)
{
    half neg_x = create_from_bits<float>("1" "10001110" "10010011111000010000100");
    half neg_x2 = create_from_bits<float>("1" "10001110" "10010011101000010000100");
    half x = create_from_bits<float>("0" "10001110" "10010011111000010000100");
    half x2 = create_from_bits<float>("0" "10001110" "10010011101000010000100");
    half x3 = create_from_bits<float>("0" "10001110" "10010011101000000000000");
    half x4 = create_from_bits<float>("0" "10001110" "10010011111000000000000");

    EXPECT_EQ(get_bits(x), get_bits("0" "11110" "1001010000"));
    EXPECT_EQ(get_bits(x2), get_bits("0" "11110" "1001001111"));
    EXPECT_EQ(get_bits(x3), get_bits("0" "11110" "1001001110"));
    EXPECT_EQ(get_bits(x4), get_bits("0" "11110" "1001010000"));
    EXPECT_EQ(get_bits(neg_x), get_bits("1" "11110" "1001010000"));
    EXPECT_EQ(get_bits(neg_x2), get_bits("1" "11110" "1001001111"));
}


TEST(FloatToHalf, RoundsNormalDownBelowTie)
{
    half x = create_from_bits<float>("0" "01111111" "00000000010111111111111");

    ASSERT_EQ(get_bits(x), get_bits("0" "01111" "0000000001"));
}


TEST(FloatToHalf, RoundsUpIntoNextExponent)
{
    half x = create_from_bits<float>("0" "01111111" "11111111111000000000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "10000" "0000000000"));
}


TEST(FloatToHalf, ConvertsRandomPositiveNumber)
{
    half x = create_from_bits<float>("0" "01101011" "00011011000001011110010");

    ASSERT_EQ(get_bits(x), get_bits("0" "00000" "0000010010"));
}


TEST(FloatToHalf, RoundsUpToEvenNumber)
{
    half x = create_from_bits<float>("0" "01101001" "11100000000000000000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "00000" "0000001000"));
}


TEST(FloatToHalf, RoundsDownToEvenNumber)
{
    half x = create_from_bits<float>("1" "01101100" "11010100000000000000000");

    ASSERT_EQ(get_bits(x), get_bits("1" "00000" "0000111010"));
}


TEST(FloatToHalf, RoundsUpAboveTie)
{
    half x = create_from_bits<float>("1" "01101100" "11010100000000000000001");

    ASSERT_EQ(get_bits(x), get_bits("1" "00000" "0000111011"));
}


TEST(FloatToHalf, RoundsDownBelowTie)
{
    half x = create_from_bits<float>("1" "01101100" "11011011111111111111111");

    ASSERT_EQ(get_bits(x), get_bits("1" "00000" "0000111011"));
}


TEST(FloatToHalf, LargestNumberThatConvertsToZero)
{
    half x = create_from_bits<float>("0" "01100110" "00000000000000000000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "00000" "0000000000"));
}


TEST(FloatToHalf, SmallestNumberThatDoesntConvertToZero)
{
    half x = create_from_bits<float>("0" "01100110" "00000000000000000000001");

    ASSERT_EQ(get_bits(x), get_bits("0" "00000" "0000000001"));
}


TEST(FloatToHalf, RandomNumberThatConvertsToPositiveZero)
{
    half x = create_from_bits<float>("0" "01001101" "10010100101111001101010");

    ASSERT_EQ(get_bits(x), get_bits("0" "00000" "0000000000"));
}


TEST(FloatToHalf, RandomNumberThatConvertsToNegativeZero)
{
    half x = create_from_bits<float>("1" "01001000" "10000010110100001010001");

    ASSERT_EQ(get_bits(x), get_bits("1" "00000" "0000000000"));
}


TEST(FloatToHalf, RoundsUpToSmallestNormal)
{
    half x = create_from_bits<float>("0" "01110000" "11111111110000000000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "00001" "0000000000"));
}


TEST(FloatToHalf, ConvertsSmallestNormal)
{
    half x = create_from_bits<float>("0" "01110001" "00000000000000000000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "00001" "0000000000"));
}


TEST(DoubleToHalf, RoundsUpAboveTie)
{
    half x{1.0 + 0x1p-11 + 0x1p-40};

    ASSERT_EQ(get_bits(x), get_bits("0" "01111" "0000000001"));
}


TEST(DoubleToHalf, RoundsDownBelowTie)
{
    half x{1.0 + 0x1p-10 + 0x1p-11 - 0x1p-40};

    ASSERT_EQ(get_bits(x), get_bits("0" "01111" "0000000001"));
}


TEST(DoubleToHalf, RoundsDownToLargestNumber)
{
    half x{65520.0 - 0x1p-30};

    ASSERT_EQ(get_bits(x), get_bits("0" "11110" "1111111111"));
}


TEST(DoubleToHalf, FlushesToInf)
{
    half x{1e300};

    ASSERT_EQ(get_bits(x), get_bits("0" "11111" "0000000000"));
}


TEST(DoubleToHalf, FlushesToNegInf)
{
    half x{-1e300};

    ASSERT_EQ(get_bits(x), get_bits("1" "11111" "0000000000"));
}


TEST(DoubleToHalf, FlushesToZero)
{
    half x{1e-300};

    ASSERT_EQ(get_bits(x), get_bits("0" "00000" "0000000000"));
}


TEST(DoubleToHalf, FlushesToNegZero)
{
    half x{-1e-300};

    ASSERT_EQ(get_bits(x), get_bits("1" "00000" "0000000000"));
}


TEST(DoubleToHalf, ConvertsNan)
{
    half x{std::numeric_limits<double>::quiet_NaN()};

    ASSERT_EQ(get_bits(x), get_bits("0" "11111" "1111111111"));
}


TEST(HalfToFloat, ConvertsOne)
{
    float x = create_from_bits<half>("0" "01111" "0000000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "01111111" "00000000000000000000000"));
}


TEST(HalfToFloat, ConvertsZero)
{
    float x = create_from_bits<half>("0" "00000" "0000000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "00000000" "00000000000000000000000"));
}


TEST(HalfToFloat, ConvertsNegZero)
{
    float x = create_from_bits<half>("1" "00000" "0000000000");

    ASSERT_EQ(get_bits(x), get_bits("1" "00000000" "00000000000000000000000"));
}


TEST(HalfToFloat, ConvertsInf)
{
    float x = create_from_bits<half>("0" "11111" "0000000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "11111111" "00000000000000000000000"));
}


TEST(HalfToFloat, ConvertsNegInf)
{
    float x = create_from_bits<half>("1" "11111" "0000000000");

    ASSERT_EQ(get_bits(x), get_bits("1" "11111111" "00000000000000000000000"));
}


TEST(HalfToFloat, ConvertsNan)
{
    float x = create_from_bits<half>("0" "11111" "0001001000");

    ASSERT_EQ(get_bits(x), get_bits("0" "11111111" "11111111111111111111111"));
}


TEST(HalfToFloat, ConvertsNegNan)
{
    float x = create_from_bits<half>("1" "11111" "0000000001");

    ASSERT_EQ(get_bits(x), get_bits("1" "11111111" "11111111111111111111111"));
}


TEST(HalfToFloat, ExtendsSmallNumber)
{
    float x = create_from_bits<half>("0" "00001" "1000010001");

    ASSERT_EQ(get_bits(x), get_bits("0" "01110001" "10000100010000000000000"));
}


TEST(HalfToFloat, ConvertsSmallestNormal)
{
    float x = create_from_bits<half>("0" "00001" "0000000000");

    ASSERT_EQ(get_bits(x), get_bits("0" "01110001" "00000000000000000000000"));
}


TEST(HalfToFloat, ExtendsLargeNumber)
{
    float x = create_from_bits<half>("1" "11110" "1001001111");

    ASSERT_EQ(get_bits(x), get_bits("1" "10001110" "10010011110000000000000"));
}


TEST(HalfToFloat, ConvertsPositiveRandomDenormal)
{
    float x = create_from_bits<half>("0" "00000" "1110101100");

    ASSERT_EQ(get_bits(x), get_bits("0" "01110000" "11010110000000000000000"));
}


TEST(HalfToFloat, ConvertsNegativeRandomDenormal)
{
    float x = create_from_bits<half>("1" "00000" "0010111101");

    ASSERT_EQ(get_bits(x), get_bits("1" "01101110" "01111010000000000000000"));
}


TEST(HalfToFloat, ConvertsSmallestPositiveDenormal)
{
    float x = create_from_bits<half>("0" "00000" "0000000001");

    ASSERT_EQ(get_bits(x), get_bits("0" "01100111" "00000000000000000000000"));
}


TEST(HalfToFloat, ConvertsSmallestNegativeDenormal)
{
    float x = create_from_bits<half>("1" "00000" "1111111111");

    ASSERT_EQ(get_bits(x), get_bits("1" "01110000" "11111111100000000000000"));
}


TEST(HalfToFloat, ConvertsLargestPositiveDenormal)
{
    float x = create_from_bits<half>("0" "00000" "1111111111");

    ASSERT_EQ(get_bits(x), get_bits("0" "01110000" "11111111100000000000000"));
}


TEST(HalfToFloat, ConvertsLargestNegativeDenormal)
{
    float x = create_from_bits<half>("1" "00000" "0000000001");

    ASSERT_EQ(get_bits(x), get_bits("1" "01100111" "00000000000000000000000"));
}


// clang-format on


TEST(HalfToFloat, RoundTripsAllValues)
{
    for (std::uint32_t i = 0; i < 0x10000; ++i) {
        const auto bits = static_cast<std::uint16_t>(i);
        const bool is_nan = (bits & 0x7c00) == 0x7c00 && (bits & 0x03ff) != 0;
        // NaNs come back with all significand bits set
        const auto expected =
            is_nan ? static_cast<std::uint16_t>(bits | 0x7fff) : bits;

        const half x{static_cast<float>(half::create_from_bits(bits))};

        ASSERT_EQ(get_bits(x), std::bitset<16>(expected));
    }
}


TEST(FloatToHalf, RoundsAtEveryMidpoint)
{
    // the midpoint between neighboring halves rounds to the even one, the
    // floats next to it to the closer one; infinity counts as 2^16
    for (std::uint16_t bits = 0; bits <= 0x7bff; ++bits) {
        const auto next = static_cast<std::uint16_t>(bits + 1);
        const auto even = (bits & 1) ? next : bits;
        const auto lower = static_cast<float>(half::create_from_bits(bits));
        const auto upper =
            bits == 0x7bff ? 0x1p16f
                           : static_cast<float>(half::create_from_bits(next));
        const auto mid = (lower + upper) / 2;
        for (std::uint16_t sign : {0x0000, 0x8000}) {
            const auto factor = sign ? -1.0f : 1.0f;

            const half below{factor * std::nextafter(mid, lower)};
            const half at{factor * mid};
            const half above{factor * std::nextafter(mid, upper)};

            ASSERT_EQ(get_bits(below), std::bitset<16>(sign | bits));
            ASSERT_EQ(get_bits(at), std::bitset<16>(sign | even));
            ASSERT_EQ(get_bits(above), std::bitset<16>(sign | next));
        }
    }
}


TEST(DoubleToHalf, RoundsAtEveryMidpoint)
{
    // as for float, but the values next to a midpoint are closer to it than
    // float precision
    for (std::uint16_t bits = 0; bits <= 0x7bff; ++bits) {
        const auto next = static_cast<std::uint16_t>(bits + 1);
        const auto even = (bits & 1) ? next : bits;
        const auto lower = static_cast<double>(half::create_from_bits(bits));
        const auto upper =
            bits == 0x7bff ? 65536.0
                           : static_cast<double>(half::create_from_bits(next));
        const auto mid = (lower + upper) / 2;
        for (std::uint16_t sign : {0x0000, 0x8000}) {
            const double factor = sign ? -1 : 1;

            const half below{factor * std::nextafter(mid, lower)};
            const half at{factor * mid};
            const half above{factor * std::nextafter(mid, upper)};

            ASSERT_EQ(get_bits(below), std::bitset<16>(sign | bits));
            ASSERT_EQ(get_bits(at), std::bitset<16>(sign | even));
            ASSERT_EQ(get_bits(above), std::bitset<16>(sign | next));
        }
    }
}
