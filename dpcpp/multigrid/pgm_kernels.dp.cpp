// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include <ginkgo/config.hpp>

#if !GKO_SYCL_ACPP
#include <oneapi/dpl/algorithm>
#endif

#include "core/multigrid/pgm_kernels.hpp"

#include <memory>

#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/math.hpp>

#if GKO_SYCL_ACPP
#include "dpcpp/base/host_fallback.hpp"
#else
#include "dpcpp/base/onedpl.hpp"
#endif
#include "dpcpp/components/atomic.dp.hpp"


namespace gko {
namespace kernels {
namespace dpcpp {
/**
 * @brief The PGM solver namespace.
 *
 */
namespace pgm {


template <typename IndexType>
void match_edge(std::shared_ptr<const DefaultExecutor> exec,
                const array<IndexType>& strongest_neighbor,
                array<IndexType>& agg)
{
    exec->get_queue()->submit([size = agg.get_size(), agg = agg.get_data(),
                               strongest_neighbor =
                                   strongest_neighbor.get_const_data()](
                                  sycl::handler& cgh) {
        cgh.parallel_for(
            sycl::range<1>{static_cast<std::size_t>(size)},
            [=](sycl::id<1> idx_id) {
                auto tidx = static_cast<IndexType>(idx_id[0]);
                if (load(agg + tidx, sycl::memory_order_relaxed) != -1) {
                    return;
                }
                auto neighbor = strongest_neighbor[tidx];
                if (neighbor != -1 && strongest_neighbor[neighbor] == tidx &&
                    tidx <= neighbor) {
                    store(agg + tidx, tidx, sycl::memory_order_relaxed);
                    store(agg + neighbor, tidx, sycl::memory_order_relaxed);
                }
            });
    });
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_PGM_MATCH_EDGE_KERNEL);


#if GKO_SYCL_ACPP
// no oneDPL: sort and segmented reduction of the coarse matrix on the host


template <typename IndexType>
void sort_agg(std::shared_ptr<const DefaultExecutor> exec, IndexType num,
              IndexType* row_idxs, IndexType* col_idxs)
{
    using namespace host_fallback;
    const auto n = static_cast<size_type>(num);
    const auto rows = to_host(exec, row_idxs, n);
    const auto cols = to_host(exec, col_idxs, n);
    const auto perm = row_major_permutation(rows, cols);
    to_device(exec, permute(rows, perm), row_idxs);
    to_device(exec, permute(cols, perm), col_idxs);
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_PGM_SORT_AGG_KERNEL);


template <typename ValueType, typename IndexType>
void sort_row_major_with_mapping(std::shared_ptr<const DefaultExecutor> exec,
                                 size_type nnz, IndexType* row_idxs,
                                 IndexType* col_idxs, ValueType* vals,
                                 IndexType* mapping_cols)
{
    using namespace host_fallback;
    const auto rows = to_host(exec, row_idxs, nnz);
    const auto cols = to_host(exec, col_idxs, nnz);
    const auto perm = row_major_permutation(rows, cols);
    to_device(exec, permute(rows, perm), row_idxs);
    to_device(exec, permute(cols, perm), col_idxs);
    to_device(exec, permute(to_host(exec, vals, nnz), perm), vals);
    to_device(exec, permute(to_host(exec, mapping_cols, nnz), perm),
              mapping_cols);
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PGM_SORT_ROW_MAJOR_WITH_MAPPING);


template <typename ValueType, typename IndexType>
void compute_coarse_coo(std::shared_ptr<const DefaultExecutor> exec,
                        size_type fine_nnz, const IndexType* row_idxs,
                        const IndexType* col_idxs, const ValueType* vals,
                        matrix::view::coo<ValueType, IndexType> coarse_coo,
                        IndexType* mapping_rows)
{
    using namespace host_fallback;
    if (fine_nnz == 0) {
        return;
    }
    // input is sorted row-major: reduce runs of equal (row, col)
    const auto rows = to_host(exec, row_idxs, fine_nnz);
    const auto cols = to_host(exec, col_idxs, fine_nnz);
    const auto fine_vals = to_host(exec, vals, fine_nnz);
    std::vector<IndexType> c_rows;
    std::vector<IndexType> c_cols;
    std::vector<ValueType> c_vals;
    std::vector<IndexType> counts;
    for (size_type i = 0; i < fine_nnz; i++) {
        if (i == 0 || rows[i] != rows[i - 1] || cols[i] != cols[i - 1]) {
            c_rows.push_back(rows[i]);
            c_cols.push_back(cols[i]);
            c_vals.push_back(fine_vals[i]);
            counts.push_back(one<IndexType>());
        } else {
            c_vals.back() += fine_vals[i];
            counts.back() += one<IndexType>();
        }
    }
    to_device(exec, c_rows, coarse_coo.row_idxs);
    to_device(exec, c_cols, coarse_coo.col_idxs);
    to_device(exec, c_vals, coarse_coo.values);
    if (mapping_rows) {
        to_device(exec, counts, mapping_rows);
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PGM_COMPUTE_COARSE_COO);


#else  // GKO_SYCL_ACPP


template <typename IndexType>
void sort_agg(std::shared_ptr<const DefaultExecutor> exec, IndexType num,
              IndexType* row_idxs, IndexType* col_idxs)
{
    auto policy = onedpl_policy(exec);
    auto it = oneapi::dpl::make_zip_iterator(row_idxs, col_idxs);
    std::sort(policy, it, it + num, [](auto a, auto b) {
        return std::tie(std::get<0>(a), std::get<1>(a)) <
               std::tie(std::get<0>(b), std::get<1>(b));
    });
}

GKO_INSTANTIATE_FOR_EACH_INDEX_TYPE(GKO_DECLARE_PGM_SORT_AGG_KERNEL);


template <typename ValueType, typename IndexType>
void sort_row_major_with_mapping(std::shared_ptr<const DefaultExecutor> exec,
                                 size_type nnz, IndexType* row_idxs,
                                 IndexType* col_idxs, ValueType* vals,
                                 IndexType* mapping_cols)
{
    auto policy = onedpl_policy(exec);
    // mapping_cols has to be permuted along with the values, it is what
    // relates a coarse nonzero back to the fine nonzeros it is made of
    auto it =
        oneapi::dpl::make_zip_iterator(row_idxs, col_idxs, vals, mapping_cols);
    // Because reduce_by_segment is not deterministic, so we do not need
    // stable_sort
    // TODO: If we have deterministic reduce_by_segment, it should be
    // stable_sort
    std::sort(policy, it, it + nnz, [](auto a, auto b) {
        return std::tie(std::get<0>(a), std::get<1>(a)) <
               std::tie(std::get<0>(b), std::get<1>(b));
    });
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PGM_SORT_ROW_MAJOR_WITH_MAPPING);


template <typename ValueType, typename IndexType>
class coarse_coo_policy {};


template <typename ValueType, typename IndexType>
class coarse_coo_count_policy {};


template <typename ValueType, typename IndexType>
void compute_coarse_coo(std::shared_ptr<const DefaultExecutor> exec,
                        size_type fine_nnz, const IndexType* row_idxs,
                        const IndexType* col_idxs, const ValueType* vals,
                        matrix::view::coo<ValueType, IndexType> coarse_coo,
                        IndexType* mapping_rows)
{
    // WORKAROUND: reduce_by_segment needs unique policy. Otherwise, dpcpp
    // throws same mangled name error. Related:
    // https://github.com/oneapi-src/oneDPL/issues/507
    auto policy = oneapi::dpl::execution::make_device_policy<
        coarse_coo_policy<ValueType, IndexType>>(*exec->get_queue());
    auto key_it = oneapi::dpl::make_zip_iterator(row_idxs, col_idxs);

    auto coarse_key_it = oneapi::dpl::make_zip_iterator(coarse_coo.row_idxs,
                                                        coarse_coo.col_idxs);
    auto key_equal = [](auto a, auto b) {
        return std::tie(std::get<0>(a), std::get<1>(a)) ==
               std::tie(std::get<0>(b), std::get<1>(b));
    };

    oneapi::dpl::reduce_by_segment(policy, key_it, key_it + fine_nnz, vals,
                                   coarse_key_it, coarse_coo.values, key_equal,
                                   [](auto a, auto b) { return a + b; });
    if (mapping_rows) {
        // count how many fine nonzeros are reduced into each coarse nonzero.
        // Reducing a constant one over the same segments in a second pass is
        // cheaper to write than threading a second value through the
        // reduction above, and it only runs when the mapping is requested.
        // oneDPL has no constant iterator, so transform a counting one.
        auto count_policy = oneapi::dpl::execution::make_device_policy<
            coarse_coo_count_policy<ValueType, IndexType>>(*exec->get_queue());
        auto ones = oneapi::dpl::make_transform_iterator(
            oneapi::dpl::counting_iterator<IndexType>(0),
            [](IndexType) { return one<IndexType>(); });
        // the keys come out the same as above, so write them again rather
        // than allocating somewhere to discard them to
        oneapi::dpl::reduce_by_segment(
            count_policy, key_it, key_it + fine_nnz, ones, coarse_key_it,
            mapping_rows, key_equal, [](auto a, auto b) { return a + b; });
    }
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_PGM_COMPUTE_COARSE_COO);


#endif  // GKO_SYCL_ACPP


}  // namespace pgm
}  // namespace dpcpp
}  // namespace kernels
}  // namespace gko
