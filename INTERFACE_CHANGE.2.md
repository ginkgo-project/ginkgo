This file collects the interface break introduced by Ginkgo 2.0
If we still support the same function in different way, we will provide how to change the usage.

# Removed Interface


## Clear Separation between Operators and Vectors [#1888](https://github.com/ginkgo-project/ginkgo/issues/1888)

Ginkgo now cleanly separates the two concepts of a linear operator (`LinOp`) and a vector (`AbstractMultiVector`).

The main changes due to this feature are:

- A new abstract interface called `AbstractMultiVector`.
- `LinOp->apply` only accepts `AbstractMultiVector` as input.
- Splitting of `matrix::Dense` into two classes with either matrix or vector functionality.

### Recommendations for Users

If your code doesn't compile, here are some things to check for:

- Replace usage of `matrix::Dense` by `matrix::MultiVector` when creating vectors. (For `distributed::Vector` no such
  change is necessary.)
- Store vectors (both `matrix::MultiVector` and `distributed::Vector`) as `std::unique_ptr<gko::AbstractMultiVector>`
  instead of `std::unique_ptr<gko::LinOp>`.

If the code now compiles, but you get runtime exceptions, then check the following:

- Try to replace generically typed arguments to `LinOp::apply` with concretely typed arguments (e.g. `matrix::Csr`
  instead of `LinOp`).
- Use a different function than `LinOp::apply`, e.g. `matrix::Csr::multiply`.

If you derived from either `matrix::Dense` or `distributed::Vector`, please consider to derive from
`gko::AbstractMultiVector` directly.

### Abstract Multi-Vector Interface

The class `AbstractMultiVector` describes an interface for the vectors used in Ginkgo. A vector with a type derived from
it is expected to work in our solvers. Our matrices **still require** `matrix::MultiVector` or `distributed::Vector` as inputs.

**Exceptions:** The following solvers expect `matrix::MultiVector` as inputs:

- `solver::Bicg`,
- `solver::Direct`,
- `solver::Idr`,
- `solver::LowerTrs` and `solver::UpperTrs`,

Most of our preconditioners require a concrete type, such as `matrix::MultiVector` or `distributed::Vector`. In some
cases, e.g. `preconditioner::Ic` with custom solver type, they may work with other derived types.

The interface provides methods in the following categories:

- creation, i.e. creating new vectors with the same dynamic type as the input vector,
- complex handling, i.e. creating complex or absolute vectors, or real/imaginary views,
- pointwise operations (scaling, adding, ...), i.e. the typical BLAS-1 operations,
- reductions (dot product, norm, ...), i.e. more BLAS-1 operations,
- (sub-)views, i.e. zero-copy view of a subset of rows and columns,
- precision conversion, i.e. creating a _temporary_ vector in a new precision.

Except of the precision conversion, these were already part of the existing vector classes in Ginkgo. The precision
conversion is a new formalization of the existing `detail::temporary_conversion` and the `precision_dispatch` (and
similar) functions. Previously, you could get a temporary conversion of type `matrix::Dense<float>` from a
`matrix::Dense<double>` through:
```c++
auto in = gko::matrix::Dense<double>::create(exec);
auto tmp = gko::make_temporary_conversion<float>(in);
```
Or use it in:
```c++
auto in = gko::matrix::Dense<double>::create(exec);
gko::precision_dispatch<float>(
  [](auto converted_in) {
    assert(dynamic_cast<gko::matrix::Dense<float>*>(converted_in.get()));
  }, in);
```

With the precision conversion being part of the interface, converting a vector reduces to:
```c++
auto in = gko::matrix::Dense<double>::create(exec);
auto tmp = in->as_precision(gko::precision::fp32);
```
The result is still a `gko::temporary_conversion`. This means that the temporary object may not outlive the original
vector and the original vector shouldn't be modified. After the temporary object goes out of scope, its values are
copied back to the original vector. This doesn't happen for conversions of `const` vectors.

The updated `gko::temporary_conversion` is also now compatible with the `gko::as` casting to cast from a abstract type
to a derived type.

### `LinOp->apply`

Calling `LinOp::apply` with inputs of type `LinOp` is not available anymore. In practice, it was never well-supported,
since our matrices and solvers dynamically cast the inputs to either `matrix::Dense` or `distributed::Vector` anyway.
Only very few exception accepted other inputs. Current usages of apply with parameters other than `matrix::Dense` or
`distributed::Vector` are:

- `matrix::Dense`: inputs of type `matrix::Dense`,
- `matrix::Diagonal`: inputs of type `matrix::Csr`,
- `matrix::Csr`: inputs of type `matrix::Csr`, or `matrix::Identity` and `matrix::Csr`.

This functionality is _not lost_. Both are still available, although through different means.

The `matrix::Diagonal` class has additional overloads of the apply function for scaling CSR matrices:
```c++
void apply(ptr_param<const Csr<ValueType, int32>> b,
           ptr_param<Csr<ValueType, int32>> x) const;

void apply(ptr_param<const Csr<ValueType, int64>> b,
           ptr_param<Csr<ValueType, int64>> x) const
```
**Note:** Compared to the previous apply overload, these overloads only accept arguments with _static_ type of
`matrix::Csr`. Previously it was enough to have `matrix::Csr` as _dynamic_ type and `LinOp` as _static_ type.

The `matrix::Csr` already provides differently named methods for the removed apply implementations, which are still
available:

- `matrix::Csr::multiply(other) -> std::unique_ptr<matrix::Csr>` computes the sparse matrix times matrix product
  (SpGEMM) and returns the result as a new matrix.
- `matrix::Csr::scale_add(other) -> std::unique_ptr<matrix::Csr>` computes the addition of two scaled matrices
  (SpGEAM) and returns the result as a new matrix.

Both of these methods are also available as reusable overloads.

The `matrix::Dense` also supports a dense matrix-matrix product through
`matrix::Dense::multiply(other) -> std::unique_ptr<matrix::Dense>`.

Due to the splitting of `matrix::Dense`, it can't be used as an input for `LinOp::apply` anymore. An existing
`matrix::Dense` can still be passed as a view through `dense->as_const_multivector_view()` and
`dense->as_multivector_view()`.

### Splitting of `matrix::Dense`

The vector functionality of `matrix::Dense` has been extracted into its own class called `matrix::MultiVector`.

Both classes retain the original row-major, dense storage scheme. This allows to interpret a `matrix::Dense` as a
`matrix::MultiVector` on-the-fly and vice versa.

Properties of `matrix::MultiVector`:

- The main vector class for non-distributed Vectors in Ginkgo.
- All (non-batched, non-distributed) matrices require this class as inputs to their `apply`.
- Implements the `gko::AbstractMultiVector` interface.
- Notable missing functionality compared to original `matrix::Dense`
  - apply,
  - add scaled identity,
  - extract diagonal.

Properties if `matrix::Dense`:

- Non-distributed dense matrix.
- Mainly used to convert to and from any other matrix format, e.g. through `gko::initialize`.
- Implements the `gko::LinOp` interface.
- Notable missing functionality compared to original `matrix::Dense`:
  - BLAS-1 operations,
  - permutation,
  - row gather/scatter.
- The missing functionality can be accessed by `dense->as_multivector_view()->permute(...);`.
  - **Note:** if the result of such an operation is a temporary view (e.g. from `create_subview`), then the result needs
    to be cloned before it can be stored, e.g. `auto res = dense->as_multivector_view()->create_subview(...)->clone()`.

## LinOp chain apply [#2001](https://github.com/ginkgo-project/ginkgo/pull/2001)

`LinOp->apply(b1, x1)->apply(b2, x2);` is not supported. We also drop this chain support for other kinds of apply such as `Coo->apply2(b, x)`, `LinOp->apply(alpha, b, beta, x)`, and `BatchLinOp->apply(b, x)`.
To be clear, we only drop the chain behavior not LinOp apply itself. i.e. LinOp apply is still supported like the following
```
LinOp->apply(b1, x1);
LinOp->apply(b2, x2);
```

## Template Parameter for Solver Type in `preconditioner::Ic` and `preconditioner::Ilu` [#1998](https://github.com/ginkgo-project/ginkgo/pull/1998)

Providing any non-ValueType template parameter to `preconditioner::Ic` and `preconditioner::Ilu` is not supported anymore.
The first template parameter is now only used to determine the ValueType of the preconditioner.
If you used something similar to:
```c++
auto ic = preconditioner::Ic<solver::LowerTrs<double>>::build().on(exec);
```
you will now have to use:
```c++
auto ic = preconditioner::Ic<double>::build()
  .with_l_solver(solver::LowerTrs<double>::build())
  .on(exec);
```
Note that the `solver::LowerTrs` is the default solver type for `preconditioner::Ic`, i.e. the above can be shortened to
```c++
auto ic = preconditioner::Ic<double>::build().on(exec);
```
You can provide any `LinOpFactory` to `.with_l_solver()`.

The same applies to `preconditioner::Ilu`, except that the solver for both the lower triangular and upper triangular part can be provided.

## Clone is no longer available by default in Ginkgo Classes
Previously, Ginkgo provides `clone` to any class inherited from `PolymorphicObject` (or `EnablePolymorphicObject`).
We decide to move `clone` related function from default requirement to optional feature via `Cloneable` class. (see changed interface for more details)
That means `obj->clone(...)` might throw compile-time error now when the class does not support `clone`.

Except for the matrix, vector, or utilities like partition, the classes under solver/preconditioner/factorization... do not have the clone now.
If users previously rely on calling `source->clone([exec,] target)`, please use `auto target = gko::clone([exec,] source)`.
`gko::clone` can adapt whether the class has clone natively or is `Cloneable`. If no clone is supported, it will throw an runtime exception.

Factory does not support clone, either.
Users, who want to create the same factory for different executors, please create a factory without specifying executor in the components' factory.

## Meta operators can no longer be copied or moved [#2136](https://github.com/ginkgo-project/ginkgo/pull/2136)
Like `clone`, the copy and move constructors and assignment operators of the meta operators (`BlockOperator`, `Combination`, `Composition`, and `Perturbation`) are removed.
Additionally, these operators can no longer be created with an empty state.

## Solvers and preconditioners can no longer be copied or moved [#2159](https://github.com/ginkgo-project/ginkgo/pull/2159)
Like `clone`, the copy and move constructors and assignment operators of the solvers are removed, for example of `Cg`, `Ir`, `LowerTrs`, `Multigrid` and `experimental::solver::Direct`.
This also applies to custom solvers derived from `EnableSolverBase`, to the batch solvers `batch::solver::Bicgstab` and `batch::solver::Cg`, and to the preconditioners `Ic`, `Ilu`, `Isai` and `distributed::preconditioner::Schwarz`.
Solvers and preconditioners are created by their factories, so move or share the pointer to them instead.
To get a second solver for the same system, generate it again from the factory. `experimental::solver::Direct` reuses a factorization passed as its system matrix, so `factory->generate(solver->get_system_matrix())` creates a second solver that shares the factors.
`Isai` applies its approximate inverse, so to use a general, lower or upper `Isai` on another executor, clone the `Csr` matrix returned by `get_approximate_inverse()`.
Like the other factories, the `GaussSeidel` factory is no longer `Cloneable`.

## Remove HWLOC related stuff [#2060](https://github.com/ginkgo-project/ginkgo/pull/2060)
It removes the HWLOC usage in Ginkgo, `struct machine_topology`, `get_closest_pus()`,  and `get_closest_numa()`.

## Rename master executor to host executor [#2215](https://github.com/ginkgo-project/ginkgo/pull/2215)
The function `Executor::get_master()` is renamed to `Executor::get_host()`. Additionally, the `master` parameter in
`CudaExecutor::create`, `HipExecutor::create`, and `SyclExecutor::create` is renamed to `host`.

## Sellp slice lengths are removed [#2233](https://github.com/ginkgo-project/ginkgo/pull/2233)
`Sellp::get_slice_lengths()` and `Sellp::get_const_slice_lengths()` are removed.
Use `Sellp::get_const_slice_sets()` instead: the length of slice `i` is `slice_sets[i + 1] - slice_sets[i]`.

## HIP no longer supports NVIDIA GPUs [#2232](https://github.com/ginkgo-project/ginkgo/pull/2232)
The HIP backend only supports AMD GPUs now. Use the CUDA backend (`GKO_BUILD_CUDA`) for NVIDIA GPUs.
Configuring with `GKO_BUILD_HIP` and an NVIDIA HIP compiler, e.g. `HIPCXX=nvcc`, fails with an error.
This also removes:
- the macros `GINKGO_HIP_PLATFORM_HCC` and `GINKGO_HIP_PLATFORM_NVCC` from `ginkgo/config.hpp`. Code that checks them
  can assume an AMD GPU whenever HIP is used.
- the macros `GKO_HIP_STREAM_STRUCT` and `GKO_HIP_EVENT_STRUCT`. Use `ihipStream_t` and `ihipEvent_t` instead, or
  `hipStream_t` and `hipEvent_t` for the pointer types.
- the CMake variable `GINKGO_HIP_PLATFORM` from `GinkgoConfig.cmake`.

Copying data between a `CudaExecutor` and a `HipExecutor` now always throws `NotSupported`, and `memory_accessible`
between them always returns `false`. This was already the case for HIP on AMD GPUs.

## Device error macros are removed from `types.hpp` [#2249](https://github.com/ginkgo-project/ginkgo/pull/2249)
`ginkgo/core/base/types.hpp` no longer defines `GKO_DEVICE_ERROR_TYPE`, `GKO_DEVICE_ERROR_INVALID` and
`GKO_DEVICE_NO_ERROR`. They were only meant for Ginkgo's internal use. Use the CUDA or HIP names directly instead, e.g.
`cudaError_t`, `cudaErrorInvalidValue` and `cudaSuccess`.

## Remove deprecated interfaces
The following deprecated interfaces are removed. Use the replacements listed with them.

Base:
- `array::get_num_elems()` and `device_matrix_data::get_num_elems()`: use `get_size()` and
  `get_num_stored_elements()`.
- `gko::Array` and `gko::detail::ConstArrayView`: use `gko::array` and `gko::detail::const_array_view`.
- The `std::initializer_list` overloads of `create` (matrices, `matrix::MultiVector`, batch types) and of the
  `device_matrix_data` constructor: pass `gko::array<T>{exec, {...}}` instead.
- `Executor::run(op_omp, op_cuda, op_hip, op_dpcpp)`: use the overload taking a name and a reference closure first.
- `CudaExecutor::create` and `HipExecutor::create` with `device_reset` and `allocation_mode`, the `allocation_mode`
  enum, `default_cuda_alloc_mode`, `default_hip_alloc_mode`, and `set_device_reset`/`get_device_reset`: use the
  overloads taking an allocator, e.g. `CudaAllocator` or `CudaUnifiedAllocator`.
- `get_cublas_handle()`, `get_cusparse_handle()`, `get_hipblas_handle()`, `get_hipsparse_handle()`: use
  `get_blas_handle()` and `get_sparselib_handle()`.
- `gko::is_nan`: use `std::isnan`, on the real and imaginary part for complex values.
- `matrix_data::ensure_row_major_order()`: use `sort_row_major()`.
- `gko::uncaught_exception()`: use `std::uncaught_exceptions()`.
- `gko::lend()`: pass the object directly.
- The misspelled range operations such as `conj_operaton`: use the `*_operation` names.
- `GKO_FACTORY_PARAMETER`: use `GKO_FACTORY_PARAMETER_SCALAR` or `GKO_FACTORY_PARAMETER_VECTOR`.
- The header `base/precision_dispatch.hpp`: use `MultiVector::as_precision`, see above.
- The namespace aliases `gko::experimental::mpi` and `gko::experimental::distributed`: use `gko::mpi` and
  `gko::distributed`, see below.

Matrices:
- `LinOp::apply` with `matrix::Dense` arguments, see above.
- `matrix::Dense::mat_data` and `matrix::Dense::device_mat_data`: use `mat_data64`/`mat_data32` and
  `device_mat_data64`/`device_mat_data32`.
- `matrix::Identity::create(exec, dim<2>)`: use `create(exec, size_type)`.
- `matrix::Permutation`: the permute mask (`mask_type`, `row_permute`, `column_permute`, `inverse_permute`,
  `get_permute_mask()`, `set_permute_mask()`), `get_permutation_size()`, and the `create`/`create_const` overloads taking
  a `dim<2>` or a mask. Use `get_size()[0]`, `create(exec, size)`, `create(exec, indices)` and
  `create_const(exec, indices)`.
- `distributed::Matrix::get_local_matrix()` and `get_non_local_matrix()`: use `get_diag_matrix()` and
  `get_off_diag_matrix()`.
- `distributed::Matrix::create` with `recv_sizes`, `recv_offsets` and `recv_gather_idxs`: use the overload taking an
  `index_map`.

Solvers, multigrid and stopping criteria:
- `multigrid::AmgxPgm`: use `multigrid::Pgm`.
- `solver::default_krylov_dim`: use `solver::gmres_default_krylov_dim`.
- `solver::Idr::set_complex_subpsace`: use `set_complex_subspace`.
- `solver::SolverBase<MatrixType>`: use `solver::SolverBase`, which is no longer a template and replaces
  `solver::detail::SolverBaseLinOp`. Its `get_system_matrix()` returns `std::shared_ptr<const LinOp>`.
- `stop::ResidualNormReduction`, `stop::RelativeResidualNorm` and `stop::AbsoluteResidualNorm`: use `stop::ResidualNorm`
  with `baseline` set to `mode::initial_resnorm`, `mode::rhs_norm` or `mode::absolute`.
- The headers `stop/residual_norm_reduction.hpp`, `solver/lower_trs.hpp`, `solver/upper_trs.hpp` and
  `preconditioner/utils.hpp`: include `stop/residual_norm.hpp` and `solver/triangular.hpp`.

Reordering:
- `reorder::Rcm`, `reorder::ReorderingBase`, `ReorderingBaseArgs`, `ReorderingBaseFactory`,
  `EnableDefaultReorderingBaseFactory`, `GKO_ENABLE_REORDERING_BASE_FACTORY` and the header `reorder/reordering_base.hpp`:
  use `experimental::reorder::Rcm`, which generates a `matrix::Permutation`. It computes the reordering on `A + A^T`
  unless `skip_symmetrize` is set, and the inverse permutation is available through `Permutation::compute_inverse()`.
- The `reordering` parameter of `experimental::reorder::ScaledReordered` is a `std::shared_ptr<const LinOpFactory>`
  that generates a `matrix::Permutation<IndexType>`, such as `experimental::reorder::Rcm`. The
  `ScaledReordered::ReorderingBaseFactory` alias is removed.

Loggers:
- The `on_iteration_complete` overloads without stopping information: override the overload taking
  `(solver, b, x, it, r, tau, implicit_tau_sq, status, stopped)`.
- The `on_criterion_check_completed` overload without `implicit_tau_sq`: override the overload taking
  `(criterion, it, r, tau, implicit_tau_sq, x, stopping_id, set_finalized, status, one_changed, all_converged)`.
- The constructors and `create` functions taking an executor of `log::Logger`, `log::Convergence`, `log::Papi`,
  `log::Record` and `log::Stream`: use the overloads without the executor.

CMake:
- `GINKGO_BUILD_DPCPP`, `GINKGO_COMPILER_FLAGS` and `GINKGO_CUDA_COMPILER_FLAGS`: use `GKO_BUILD_SYCL`,
  `CMAKE_CXX_FLAGS` and `CMAKE_CUDA_FLAGS`. Configuring fails while one of them is set.

# Changed Interface
## Clone related function is not longer belonging to PolymorphicObject [#2005](https://github.com/ginkgo-project/ginkgo/pull/2005)
For those classes supporting clone, the clone is still available under concreate type or via `Cloneable` class.
Users can use `as<ConcreteType>(as<Cloneable>(pointer)->clone())` or `as<ConcreteType>(as<gko::Cloneable>(pointer)->clone(exec))` to have the clone object when the pointer is base type like `LinOp`.
If the object is the concrete type like Dense and Csr, `pointer->clone()` and `pointer->clone(exec)` works the same as previous version.

If Users have their own class inherit from something like `EnableLinOp`, users only need to inherit from `LinOp` for `apply` function and optionally inherit from `EnableCloneable<ConcreteType>` for `clone` function.

## Csr create function with the strategy
The `Csr::strategy` classes are removed.
To create a Csr matrix with a specific strategy, use the enum `gko::matrix::csr::spmv_strategy` instead.
For example, `std::make_shared<Csr<>>(exec, std::make_shared<Csr<>::classical>())` becomes
`std::make_shared<Csr<>>(exec, csr::spmv_strategy::classical)`.
The same applies to `with_l_strategy` and `with_u_strategy` of the factorizations.
`csr->get_strategy` will now return the enum value instead of a shared_ptr.
We use `automatic` in enum not `automatical` like old shared_ptr usage.
**Note:** It is not possible to have a custom load_balance strategy with the new interface. (Please let us know if you need it)

## Stopping criterion check returns `stopping_indicators` [#1897](https://github.com/ginkgo-project/ginkgo/pull/1897)
`Criterion::check`, `Criterion::Updater::check`, and `Criterion::check_impl` no longer take the `bool* one_changed` output parameter.
They return `stopping_indicators` instead of `bool`, where `all_converged` is the previous return value and `one_changed` the previous output parameter.
If you used something similar to:
```c++
bool one_changed{};
bool all_converged = criterion->update()
                         .num_iterations(iter)
                         .check(stopping_id, true, &stop_status, &one_changed);
```
you will now have to use:
```c++
auto indicators = criterion->update()
                      .num_iterations(iter)
                      .check(stopping_id, true, &stop_status);
// indicators.all_converged, indicators.one_changed
```
Custom criteria override `stopping_indicators check_impl(uint8, bool, array<stopping_status>*, const Updater&)` and return both values instead of writing to `one_changed`.

## Distributed/mpi namespaces are no longer experimental
The namespaces `gko::experimental::distributed` and `gko::experimental::mpi` are no longer experimental.
They are now found under `gko::distributed` and `gko::mpi`. Code that uses qualified names like
`gko::experimental::distributed::Matrix`, or declares or specializes entities inside
`namespace gko { namespace experimental { namespace distributed { ... } } }`, has to use
`gko::distributed` instead (or `gko::mpi`).

## `ReferenceExecutor` no longer derives from `OmpExecutor`
`ReferenceExecutor` is now a sibling of `OmpExecutor`, `CudaExecutor`, `HipExecutor` and `SyclExecutor`, all of them
deriving directly from `Executor`. This has the following consequences:
- A `ReferenceExecutor` can no longer be converted to an `OmpExecutor`, i.e.
  `std::dynamic_pointer_cast<const OmpExecutor>(ref)` returns `nullptr`.
- `ReferenceExecutor` no longer provides `get_num_cores()`, `get_num_threads_per_core()` and `get_num_omp_threads()`.
- Custom `Operation`s are no longer run with the `OmpExecutor` overload on a `ReferenceExecutor`. If an `Operation` does
  not override `run(std::shared_ptr<const ReferenceExecutor>)`, running it on a `ReferenceExecutor` throws
  `NotImplemented`. To keep the previous behavior, override the `ReferenceExecutor` overload and forward to the same
  implementation as the `OmpExecutor` overload.

## Sellp slice sets use `int64` [#2233](https://github.com/ginkgo-project/ginkgo/pull/2233)
`Sellp::get_slice_sets()` and `Sellp::get_const_slice_sets()` return pointers to `int64` instead of `size_type`.

## ParICT parameter `lt_strategy` is now called `lh_strategy`
The ParICT parameter `lt_strategy` and its respective setter `with_lt_strategy` were changed
to `lh_strategy` and `with_lh_strategy`.
The parameter gives the strategy which will be used by the L^H matrix in ParICT.
Be aware that this may also require changes in your configuration!

## `get_lt_factor` is now called `get_lh_factor`
The member function `get_lt_factor()` of the factorizations `Ic`, `ParIc` and `ParIct` is now called
`get_lh_factor()`. It returns the conjugate transpose L^H of the lower factor, as before.

## DpcppExecutor is now called SyclExecutor
The SYCL executor class is now called `SyclExecutor`, previously `DpcppExecutor`.

## DpcppTimer is now called SyclTimer
The timer class for the `SyclExecutor` is now called `SyclTimer`, previously `DpcppTimer`.

## `dpcpp_queue_property` is now called `sycl_queue_property`
The enum class for the properties of the SYCL queue, which is passed to `SyclExecutor::create`,
is now called `sycl_queue_property`, previously `dpcpp_queue_property`.

## The distributed `Partition` is now called `partition`
The class `distributed::Partition` is now called `distributed::partition`.
It no longer derives from `PolymorphicObject` and `EnableCloneable`.
Thus, a partition can no longer be cast to `PolymorphicObject` or have loggers attached.
`partition` still implements the member functions `get_executor()`, `clone()` and `clone(exec)`.
However, `copy_from`, `move_from`, `convert_to`, `move_to` and `create_default` are removed.

## `matrix::Identity` and `batch::matrix::Identity` have no value type [#2196](https://github.com/ginkgo-project/ginkgo/issues/2196)
`matrix::Identity`, `matrix::IdentityFactory`, and `batch::matrix::Identity` are no longer class templates.
`matrix::Identity<ValueType>` has to be replaced by `matrix::Identity` (and likewise for the other two).
The member type `value_type` is removed from all three classes,
and `absolute_type` and `complex_type` are removed from `batch::matrix::Identity`.

The advanced apply `x = alpha * b + beta * x` of `matrix::Identity` is now computed in the precision of `x`,
instead of converting the vectors to the precision of the Identity first.
Mixing real and complex vectors follows the rules of the vector classes:
real scalars can be applied to complex vectors, everything else throws.

`batch::matrix::Identity::apply` accepts (smart) pointers to `batch::MultiVector<ValueType>` of any value type,
as long as all parameters share the same value type.

## The `GINKGO_` prefix is now `GKO_` [#2252](https://github.com/ginkgo-project/ginkgo/pull/2252)
The CMake options, the variables set by `GinkgoConfig.cmake` and the macros in `ginkgo/config.hpp` that started with
`GINKGO_` now start with `GKO_`, e.g. `GKO_BUILD_CUDA` instead of `GINKGO_BUILD_CUDA` and `GKO_HAVE_GPU_AWARE_MPI`
instead of `GINKGO_HAVE_GPU_AWARE_MPI`. Options that are still set with the old name, e.g. in an existing build
directory, are moved to the new name with a warning. `GinkgoConfig.cmake` and `ginkgo/config.hpp` still define the old
names, but they are deprecated: reading a `GINKGO_` variable from `GinkgoConfig.cmake` prints a deprecation warning.

## The SYCL backend uses `sycl` instead of `dpcpp` in its names [#2260](https://github.com/ginkgo-project/ginkgo/pull/2260)
The names of the SYCL backend no longer contain `dpcpp`:
- the library `ginkgo_dpcpp` is now `ginkgo_sycl`, with the CMake target `Ginkgo::ginkgo_sycl`, and
  `version_info::dpcpp_version` is now `version_info::sycl_version`.
- the kernel namespace `gko::kernels::dpcpp` is now `gko::kernels::sycl`. Operations registered with
  `GKO_REGISTER_OPERATION` need their SYCL kernels in the new namespace.
- the executor name `dpcpp` of the examples and benchmarks, e.g. `--executor=dpcpp`, is now `sycl`.
- the option `GINKGO_DPCPP_SINGLE_MODE` is now `GKO_SYCL_SINGLE_MODE`, the variables `GINKGO_DPCPP_VERSION`,
  `GINKGO_DPCPP_MAJOR_VERSION` and `GINKGO_DPCPP_FLAGS` of `GinkgoConfig.cmake` are now `GKO_SYCL_VERSION`,
  `GKO_SYCL_MAJOR_VERSION` and `GKO_SYCL_FLAGS`, and the macros `GINKGO_DPCPP_MAJOR_VERSION` and
  `GINKGO_DPCPP_MINOR_VERSION` of `ginkgo/config.hpp` are now `GKO_SYCL_MAJOR_VERSION` and `GKO_SYCL_MINOR_VERSION`.
  The old names are handled like the other `GINKGO_` names above.
