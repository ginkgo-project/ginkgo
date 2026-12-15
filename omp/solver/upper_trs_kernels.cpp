// SPDX-FileCopyrightText: 2017 - 2026 The Ginkgo authors
//
// SPDX-License-Identifier: BSD-3-Clause

#include "core/solver/upper_trs_kernels.hpp"

#include <memory>
#include <optional>

#include <omp.h>

#include <ginkgo/core/base/array.hpp>
#include <ginkgo/core/base/exception_helpers.hpp>
#include <ginkgo/core/base/math.hpp>
#include <ginkgo/core/base/types.hpp>
#include <ginkgo/core/matrix/csr.hpp>
#include <ginkgo/core/solver/triangular.hpp>

#include "core/base/mixed_precision_types.hpp"
#include "core/matrix/multivector_kernels.hpp"
#include "core/solver/common_trs_helpers.hpp"
#include "omp/components/atomic.hpp"


namespace gko {
namespace kernels {
namespace omp {
/**
 * @brief The UPPER_TRS solver namespace.
 *
 */
namespace upper_trs {


void should_perform_transpose(std::shared_ptr<const OmpExecutor> exec,
                              bool& do_transpose)
{
    do_transpose = false;
}


template <typename ValueType, typename IndexType>
void generate(std::shared_ptr<const OmpExecutor> exec,
              matrix::view::csr<const ValueType, const IndexType> matrix,
              std::shared_ptr<solver::SolveStruct>& solve_struct,
              bool unit_diag, const solver::trisolve_algorithm algorithm,
              const size_type num_rhs)
{
    // This generate kernel is here to allow for a more sophisticated
    // implementation as for other executors. This kernel would perform the
    // "analysis" phase for the triangular matrix.
}

GKO_INSTANTIATE_FOR_EACH_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_UPPER_TRS_GENERATE_KERNEL);


/**
 * The parameters trans_x and trans_b are used only in the CUDA executor for
 * versions <=9.1 due to a limitation in the cssrsm_solve algorithm
 */
template <typename InputValueType, typename MatrixValueType,
          typename OutputValueType, typename IndexType>
void solve(std::shared_ptr<const OmpExecutor> exec,
           matrix::view::csr<const MatrixValueType, const IndexType> matrix,
           const solver::SolveStruct* solve_struct, bool unit_diag,
           const solver::trisolve_algorithm algorithm,
           std::optional<matrix::view::dense<InputValueType>> trans_b,
           std::optional<matrix::view::dense<OutputValueType>> trans_x,
           matrix::view::dense<const InputValueType> b,
           matrix::view::dense<OutputValueType> x)
{
    using ArithmeticType =
        highest_precision<InputValueType, OutputValueType, MatrixValueType>;

    auto row_ptrs = matrix.row_ptrs;
    auto col_idxs = matrix.col_idxs;
    auto vals = matrix.values;
    const auto num_rows = matrix.size[0];
    const auto num_rhs = b.size[1];
    multivector::fill(exec, x, nan<OutputValueType>());

#pragma omp parallel for schedule(monotonic : auto) collapse(2)
    for (size_type inv_row = 0; inv_row < num_rows; ++inv_row) {
        for (size_type j = 0; j < num_rhs; ++j) {
            auto row = num_rows - 1 - inv_row;
            auto diag = one<ArithmeticType>();
            auto val = static_cast<ArithmeticType>(b(row, j));
            for (auto k = row_ptrs[row]; k < row_ptrs[row + 1]; ++k) {
                auto col = col_idxs[k];
                if (col > row) {
                    OutputValueType xval{};
                    while (is_nan_exact(xval = load_relaxed(&x(col, j)))) {
                    }
                    val = val - static_cast<ArithmeticType>(vals[k]) *
                                    static_cast<ArithmeticType>(xval);
                }
                if (col == row) {
                    diag = static_cast<ArithmeticType>(vals[k]);
                }
            }
            if (!unit_diag) {
                val /= diag;
            }
            auto out_val = static_cast<OutputValueType>(val);
            // Never publish the NaN marking unsolved entries, also when it
            // only appears after conversion to the output type.
            if (is_nan_exact(val) || is_nan_exact(out_val)) {
                out_val = zero<OutputValueType>();
            }
            store_relaxed(&x(row, j), out_val);
        }
    }
}

GKO_INSTANTIATE_FOR_EACH_MIXED_VALUE_AND_INDEX_TYPE(
    GKO_DECLARE_UPPER_TRS_SOLVE_KERNEL);


}  // namespace upper_trs
}  // namespace omp
}  // namespace kernels
}  // namespace gko
