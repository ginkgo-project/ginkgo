// SPDX-FileCopyrightText: 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

/*@GKO_PREPROCESSOR_FILENAME_HELPER@*/

#ifdef GKO_COMPILING_OMP
#include "omp/components/bucket_sort.hpp"
#else
#include "common/cuda_hip/components/bucket_sort.hpp"
#endif

#include <algorithm>
#include <array>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include <ginkgo/core/base/array.hpp>

#include "core/base/index_range.hpp"
#include "core/test/utils.hpp"
#include "test/utils/common_fixture.hpp"


namespace {


template <int num_buckets>
struct bucket_id {
    GKO_ATTRIBUTES int operator()(int value) const
    {
        return value % num_buckets;
    }
};


template <typename IndexType>
class BucketSort : public CommonTestFixture {
protected:
    template <int num_buckets>
    void check(std::vector<int> values)
    {
        SCOPED_TRACE(values.size());
        const bucket_id<num_buckets> bucket{};
        gko::array<int> input{exec, values.begin(), values.end()};
        gko::array<int> output{exec, values.size()};
        const auto begin = input.get_const_data();
        std::array<IndexType, num_buckets + 1> expected{};
        for (auto value : values) {
            ++expected[bucket(value) + 1];
        }
        std::partial_sum(expected.begin(), expected.end(), expected.begin());

        const auto offsets =
            gko::kernels::GKO_DEVICE_NAMESPACE::bucket_sort<num_buckets>(
                exec, begin, begin + values.size(), output.get_data(), bucket,
                workspace);

        ASSERT_EQ(offsets, expected);
        auto result = output.copy_to_host();
        // Order within a bucket is unspecified. Compare its multiset instead.
        std::sort(values.begin(), values.end(), [&](int a, int b) {
            return bucket(a) == bucket(b) ? a < b : bucket(a) < bucket(b);
        });
        for (int b = 0; b < num_buckets; ++b) {
            std::sort(result.begin() + offsets[b],
                      result.begin() + offsets[b + 1]);
        }
        ASSERT_EQ(result, values);
    }

    gko::array<IndexType> workspace{exec};
};

TYPED_TEST_SUITE(BucketSort, gko::test::IndexTypes, TypenameNameGenerator);


TYPED_TEST(BucketSort, HandlesEmptyBucketsAndDuplicates)
{
    this->template check<7>({});
    this->template check<7>({6});
    this->template check<7>({5, 1, 8, 5, 12, 3, 1, 5});
    this->template check<1>({3, 1, 4, 1, 5});
    this->template check<257>({256, 0, 513, 257, 255, 1});
}


TYPED_TEST(BucketSort, ReusesWorkspaceAcrossDistributions)
{
    std::default_random_engine rng{2172};
    std::uniform_int_distribution<int> dist{0, 9999};
    std::vector<int> values(100003);
    std::generate(values.begin(), values.end(), [&] { return dist(rng); });
    this->template check<10>(values);

    std::fill(values.begin(), values.end(), 42);
    values.front() = 0;
    values.back() = 9;
    this->template check<10>(values);
    this->template check<10>({});
}


TEST_F(CommonTestFixture, BucketSortRejectsUnrepresentableOffsets)
{
    const auto size = gko::int64{std::numeric_limits<gko::int32>::max()} + 1;
    const auto begin = gko::index_iterator<gko::int64>{};
    gko::array<gko::int32> workspace{exec};
    gko::array<gko::int64> output{exec};

    ASSERT_THROW(gko::kernels::GKO_DEVICE_NAMESPACE::bucket_sort<1>(
                     exec, begin, begin + size, output.get_data(),
                     bucket_id<1>{}, workspace),
                 gko::OverflowError);
}


}  // namespace
