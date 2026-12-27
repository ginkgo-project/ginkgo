# Contributing guidelines                         {#contributing_guidelines}

We are glad that you are interested in contributing to Ginkgo. Please have a
look at our coding guidelines before proposing a pull request.

## Table of Contents

[Most Important stuff](#most-important-stuff-a-tldr)

[Adding yourself as a contributor](#adding-yourself-as-a-contributor)

[Project Structure](#project-structure)
 * [Adding kernels](#adding-kernels)
 * [Extended header files](#extended-header-files)
 * [Using library classes](#using-library-classes)

[Git related](#git-related)
 * [Our git Workflow](#our-git-workflow)
 * [Writing good commit messages](#writing-good-commit-messages)
 * [Creating, Reviewing and Merging Pull
   Requests](#creating-reviewing-and-merging-pull-requests)

[Code Style](#code-style)
 * [Automatic code formatting](#automatic-code-formatting)
 * [Naming Scheme](#naming-scheme)
 * [Whitespace](#whitespace)
 * [Include statement grouping](#include-statement-grouping)
 * [Other Code Formatting not handled by
   ClangFormat](#other-code-formatting-not-handled-by-clangformat)
 * [CMake coding style](#cmake-coding-style)

[Helper Scripts](#helper-scripts)
 * [Create a new algorithm](#create-a-new-algorithm)
 * [Converting CUDA code to HIP code](#converting-cuda-code-to-hip-code)

[Writing Tests](#writing-tests)
 * [Testing know-how](#testing-know-how)
 * [Some general rules](#some-general-rules)
 * [Writing tests for kernels](#writing-tests-for-kernels)

[Documentation style](#documentation-style)
 * [Developer targeted notes](#developer-targeted-notes)
 * [Whitespaces](#whitespaces)
 * [Documenting examples](#documenting-examples)

[Other programming comments](#other-programming-comments)
 * [C++ standard stream objects](#c-standard-stream-objects)
 * [Warnings](#warnings)
 * [Avoiding circular dependencies](#avoiding-circular-dependencies)


## Most important stuff (A TL;DR)

* Install [pre-commit](https://pre-commit.com/) and configure Ginkgo with
  `-DGINKGO_DEVEL_TOOLS=ON`, which installs the git hooks that format your
  changes when you commit. See [Automatic code
  formatting](#automatic-code-formatting) for more details.

* See [Our git workflow](#our-git-workflow) to get a quick overview of our
  workflow.

* See [Creating, Reviewing and Merging Pull
  Requests](#creating-reviewing-and-merging-pull-requests) on how to create a
  Pull request.


## Adding yourself as a contributor

If you are contributing for the first time, please add yourself to the list of
contributors in [contributors.txt](contributors.txt), in alphabetical order, with
the following info

``` text
Surname Name <email@domain> Institution(s)
```

### Declaration

Ginkgo's source is distributed with a BSD-3 clause license. By contributing to Ginkgo and adding yourself to the contributors list, you agree to the following statement (also in [contributors.txt](contributors.txt)):

``` text
I hereby place all my contributions in this codebase under a BSD-3-Clause
license, as specified in the repository's LICENSE file.
```


## Project structure

Ginkgo is divided into a `core` module with common functionalities independent
of the architecture, and several kernel modules which contain low-level
computational routines for each supported architecture:

* `include/ginkgo`: the public headers.
* `core`: the architecture-independent part of the library, the kernel
  declarations (`*_kernels.hpp`) and the unit tests of the core classes.
* `reference`: sequential reference kernels, which the kernels of all other
  backends are tested against.
* `omp`, `cuda`, `hip`, `dpcpp`: the kernels for OpenMP, CUDA, HIP and SYCL.
* `common/unified`: kernels written once for OpenMP, CUDA, HIP and SYCL.
* `common/cuda_hip`: kernels shared by CUDA and HIP. Most CUDA and HIP kernels
  live here.
* `devices`: the executor functions that need no backend compiler, in a small
  library per backend.
* `test`: the kernel tests that are built for every backend.
* `extensions`: optional integrations, such as Kokkos, the JSON and YAML
  configuration readers, and the cuDSS solver.
* `benchmark`, `examples`, `doc`: the benchmarks, the examples and the
  documentation.

### Adding kernels

The CG solver is a good model for the parts a new kernel consists of:

* `core/solver/cg_kernels.hpp` declares the kernels with `GKO_DECLARE_*` macros
  and `GKO_DECLARE_FOR_ALL_EXECUTOR_NAMESPACES`.
* `core/solver/cg.cpp` registers them with `GKO_REGISTER_OPERATION` and calls
  them through the executor.
* `reference/solver/cg_kernels.cpp` has the reference implementation, and
  `common/unified/solver/cg_kernels.cpp` the implementation for all other
  backends, in the `GKO_DEVICE_NAMESPACE` namespace.
* `core/device_hooks/solver_kernels.inc.cpp` has stubs for the kernels, used
  when a backend is not built. Each component has its own `*_kernels.inc.cpp`.
* `core/test/solver/cg.cpp`, `reference/test/solver/cg_kernels.cpp` and
  `test/solver/cg_kernels.cpp` test the class, the reference kernels and the
  device kernels.

### Extended header files

Some header files from the core module have to be extended to include special
functionality for specific architectures. An example of this is
`core/base/batch_struct.hpp`, which has a CUDA and HIP counterpart in
`common/cuda_hip/base/batch_struct.hpp`. For such files you should always
include the version from the module you are working on, and this file will
internally include its `core` counterpart.

### Using library classes

You can use and call functions of existing classes inside a kernel (that are
defined and not just declared in a header file), however, you are not allowed to
create new instances of a polymorphic class inside a kernel (or in general
inside any kernel module like cuda/hip/omp/reference) as this creates circular
dependencies between the `core` and the backend library. With this in mind, our
CI contains a job which checks if such a circular dependency exists.
These checks can be run manually using the `-DGINKGO_CHECK_CIRCULAR_DEPS=ON`
option in the CMake configuration.

For example, when creating a new matrix class `AB` by combining existing classes
`A` and `B`, the `AB::apply()` function composed of invocations to `A::apply()`
and `B::apply()` can only be defined in the core module, it is not possible to
create instances of `A` and `B` inside the `AB` kernel files. This is to avoid
the aforementioned circular dependency issue. An example for such a class is the
`Hybrid` matrix format, which uses the `apply()` of the `Ell` and `Coo` matrix
formats. Nevertheless, it is possible to call the kernels themselves directly
within the same executor. For example, `cuda::multivector::add_scaled()` can be called
from any other `cuda` kernel.

## Git related

Ginkgo uses git, the distributed version control system to track code changes
and coordinate work among its developers. A general guide to git can be found in
[its extensive documentation](https://git-scm.com/docs).

### Our git workflow

In Ginkgo, we prioritize keeping a clean history over accurate tracking of
commits. `git rebase` is hence our command of choice for pulling the latest
changes from the `develop` branch. More importantly, rebasing upon develop is
**required** before the commits of the PR are merged into the `develop` branch.
The PR is then merged with a merge commit named `Merge (#<PR number>): <PR
title>`.

### Writing good commit messages

With software sustainability and maintainability in mind, it is important to
write commit messages that are short, clear and informative. Ideally, this would
be the format to prefer:

```sh
Summary of the changes in a sentence, max 50 chars.

More detailed comments:
+ Changes that have been added.
- Changes that been removed.

Related PR: https://github.com/ginkgo-project/ginkgo/pull/<PR-number>
```

You can refer to [this informative
guide](https://chris.beams.io/posts/git-commit/) for more details.

#### Attributing credit

Git has a nice feature where it allows you to add a co-author for your commit,
if you would like to attribute credits for the changes made in the commit. This
can be done by:

```sh
Commit message.

Co-authored-by: Name <email@domain>
```

In the Ginkgo commit history, this is most common associated with suggested
improvements from code reviews.

### Creating, Reviewing and Merging Pull Requests

* The `develop` branch is the default branch to submit PR's to. From time to
  time, we merge the `develop` branch to the `main` branch and create tags on
  the `main` to create new releases of Ginkgo. Therefore, all pull requests
  must be merged into `develop`.
* Please have a look at the labels and make sure to add the relevant labels.
  The `mod:`, `reg:` and `type:` labels are added automatically from the
  changed files.
* Every push to a PR runs two CI pipelines. The Github Actions pipeline
  builds and tests Ginkgo on Linux, ARM, macOS and Windows, and runs
  clang-tidy and the coverage job. The second pipeline runs from a [mirror on
  gitlab](https://gitlab.com/ginkgo-project/ginkgo-public-ci/pipelines) and
  builds and tests the GPU backends and many compiler versions on dedicated
  machines. PRs from forks are not mirrored to GitLab; their CUDA and HIP
  builds run in GitHub Actions instead.
* By default, the Github Actions pipeline only runs a reduced set of jobs on
  pull requests, without the macOS builds. While the label `1:ST:run-full-test` or `1:ST:ready-to-merge`
  is present, every push to the branch runs the full set of jobs. Adding the
  label alone starts nothing: push again, or use "Re-run all jobs" on the latest
  CI run ("Re-run failed jobs" keeps the set of jobs the run started with). The
  label `1:ST:SKIP_ALL_CI` skips the Github Actions pipeline.
* The GitLab pipeline only runs a few quick jobs on every push. Its
  `trigger_pipeline` job starts the full pipeline if the PR has the label
  `1:ST:run-full-test` or `1:ST:ready-to-merge`, and skips it if the PR has the
  label `1:ST:skip-full-test`. Without any of these labels, its status check
  fails on purpose. After changing the labels, rerun that job or push again.
* PRs are also checked for spelling (typos), formatting and ABI changes, and
  need an entry in the [Changelog wiki
  page](https://github.com/ginkgo-project/ginkgo/wiki/Changelog) unless they
  have the label `1:ST:no-changelog-entry`. Members of the project can comment
  `format!` on a PR to have the formatting applied by a bot, and `label!` to
  update the automatic labels.
* Once a PR has been approved and the build has passed, one of the reviewers can
  add the label `1:ST:ready-to-merge`. At this point the creator/assignee of the
  PR *needs to* verify that the branch is up to date with `develop` and rebase
  it on `develop` if it is not.


## Code style

### Automatic code formatting

Ginkgo uses [pre-commit](https://pre-commit.com/) to automatically apply
code formatting when committing changes to git. The hooks are listed in
`.pre-commit-config.yaml`: C++ files are formatted by
[ClangFormat](https://clang.llvm.org/docs/ClangFormat.html) with a custom
`.clang-format` configuration file (mostly based on ClangFormat's _Google_
style), CMake files by [gersemi](https://github.com/BlankSpruce/gersemi), and
the license headers are added or updated by
[reuse](https://reuse.software/). pre-commit installs the pinned version of
each tool itself, so the result does not depend on the tools installed on your
system. __Make sure you have pre-commit set up and running properly__ before
committing anything that will end up in a pull request against
`ginkgo-project/ginkgo` repository.

Configuring Ginkgo with `-DGINKGO_DEVEL_TOOLS=ON` runs `pre-commit install`,
which installs the git hooks, and adds a `format` target that runs the hooks
on the staged files. To format all changes of your branch, run

```sh
pre-commit run --from-ref origin/develop --to-ref HEAD
```

In addition, you should __never__ modify the `.clang-format` configuration
file shipped with Ginkgo.

ClangFormat is the primary tool that helps us achieve a uniform look of Ginkgo's
codebase, while reducing the learning curve of potential contributors. However,
ClangFormat configuration is not expressive enough to incorporate the entire
coding style, so there are several additional rules that all contributed code
should follow.

_Note_: To learn more about how ClangFormat will format your code, see existing
files in Ginkgo, `.clang-format` configuration file shipped with Ginkgo, and
ClangFormat's documentation.

### Naming scheme

#### Filenames

Filenames use `snake_case` and use the following extensions:
*   C++ source files: `.cpp`
*   C++ header files: `.hpp`
*   CUDA source files: `.cu`
*   CUDA header files: `.cuh`
*   HIP source files: `.hip.cpp`
*   HIP header files: `.hip.hpp`
*   SYCL source files: `.dp.cpp`
*   SYCL header files: `.dp.hpp`
*   Source and header files in `common/cuda_hip`, which are compiled for both
    CUDA and HIP: `.cpp` and `.hpp`
*   Kernel templates and their explicit instantiations, which CMake can split
    into several files: `.template.cpp` and `.instantiate.cpp`
*   CMake utility files: `.cmake`
*   Shell scripts: `.sh`

_Note:_ A C++ source/header file is considered a `CUDA` file if it contains CUDA
code that is not guarded with `#if` guards that disable this code in non-CUDA
compilers. I.e. if a file can be compiled by a general C++ compiler, it is not
considered a CUDA file.

#### Macros

Macros (both object-like and function-like macros) use `CAPITAL_CASE`. They have
to start with `GKO_` to avoid name clashes (even if they are `#undef`-ed in the
same file!).

#### Variables

Variables use `snake_case`.

#### Constants

Constants use `snake_case`.

#### Functions

Functions use `snake_case`.

#### Structures and classes

Structures and classes which do not experience polymorphic behavior (i.e. do not
contain virtual methods, nor members which experience polymorphic behavior) use
`snake_case`.

All other structures and classes use `CamelCase`.

#### Members

All structure / class members use the same naming scheme as they would if they
were not members:
*   methods use the naming scheme for functions
*   data members the naming scheme for variables or constants
*   type members for classes / structures

Additionally, non-public data members end with an underscore (`_`).

#### Namespaces

Namespaces use `snake_case`.

#### Template parameters

* Type template parameters use `CamelCase`, for example `ValueType`.
* Non-type template parameters use `snake_case`, for example `subwarp_size`.

### Whitespace

Spaces and tabs are handled by ClangFormat, but blank lines are only partially
handled (the current configuration doesn't allow for more than 2 blank lines).
Thus, contributors should be aware of the following rules for blank lines:

1.  Top-level statements and statements directly within namespaces are separated
    with 2 blank lines. The first / last statement of a namespace is separated
    by two blank lines from the opening / closing brace of the namespace.
    1.  _exception_: if the first __or__ the last statement in the namespace is
    another namespace, then no blank lines are required
        _example_:
        ```c++
        namespace foo {


        struct x {
        };


        }  // namespace foo


        namespace bar {
        namespace baz {


        void f();


        }  // namespace baz
        }  // namespace bar
        ```

    2.  _exception_: in header files whose only purpose is to _declare_ a bunch
        of functions (e.g. the `*_kernels.hpp` files) these declarations can be
        separated by only 1 blank line (note: standard rules apply for all other
        statements that might be present in that file)
    3.  _exception_: "related" statement can have 1 blank line between them.
        "Related" is not a strictly defined adjective in this sense, but is in
        general one of:

        1.  overload of a same function,
        2.  function / class template and it's specializations,
        3.  macro that modifies the meaning or adds functionality to the
            previous / following statement.

        However, simply calling function `f` from function `g` does not imply
        that `f` and `g` are "related".
2.  Statements within structures / classes are separated with 1 blank line.
    There are no blank lines between the first / last statement in the
    structure / class.
    1.  _exception_: there is no blank line between an access modifier (`private`, `protected`, `public`) and the following statement.
       _example_:
        ```c++
        class foo {
        public:
            int get_x() const noexcept { return x_; }

            int &get_x() noexcept { return x_; }

        private:
            int x_;
        };
        ```

3.  Function bodies cannot have multiple consecutive blank lines, and a single
    blank line can only appear between two logical sections of the function.
4. Unit tests should follow the [AAA](http://wiki.c2.com/?ArrangeActAssert)
   pattern, and a single blank line must appear between consecutive "A"
   sections. No other blank lines are allowed in unit tests.
5.  Enumeration definitions should have no blank lines between consecutive
    enumerators.


### Include statement grouping

The concrete ordering will be done by `clang-format`.
Here are the rules that `clang-format` will follow.
In general, all include statements should be present on the top of the file,
ordered in the following groups, with *one* blank lines between each group:

1. Main header file (e.g. `core/foo/bar.hpp` included in `core/foo/bar.cpp`,
   or in the unit test`core/test/foo/bar.cpp`)
2. Standard library headers (e.g. `vector`)
3. Executor specific library headers (e.g. `omp.h`)
4. System third-party library headers (e.g. `papi.h`)
5. Public Ginkgo headers
6. Local headers

_Example_: A file `core/base/my_file.cpp` might have an include list like this:

```c++
#include "ginkgo/core/base/my_file.hpp"

#include <algorithm>
#include <vector>
#include <tuple>

#include <omp.h>

#include <papi.h>

#include <third_party/blas/cblas.hpp>
#include <third_party/lapack/lapack.hpp>

#include <ginkgo/core/base/executor.hpp>
#include <ginkgo/core/base/lin_op.hpp>
#include <ginkgo/core/base/types.hpp>

#include "core/base/my_file_kernels.hpp"
```

#### Main header

This section presents the handling of the main header attributed to a file.
For a given file, the main header is the header that contains the declarations of the
functions, classes, etc., which are implemented in this file.
In the previous example, this would be ` #include "ginkgo/core/base/my_file.hpp"`.
The `clang-format` tool figures out the main header. The only intervention form
a contributor is to *always* include the main header using `"..."`.

Please note that this only applies to implementation files, so files ending in `.cpp` or `.cu`.


#### Some general comments.

1. Private headers of Ginkgo should not be included within the public Ginkgo header.
2. It is a good idea to keep the headers self-sufficient, See [Google Style guide for reasoning](https://google.github.io/styleguide/cppguide.html#Self_contained_Headers).
When compiling with `GINKGO_CHECK_CIRCULAR_DEPS` enabled, this property is explicitly checked.
3. The recommendations of the `iwyu` (Include what you use) tool can be used to make sure that the headers are self-sufficient and that the compiled files ( `.cu`, `.cpp`, `.hip.cpp` ) include only what they use. Please be aware that this tool can be incorrect in some cases.


### Other Code Formatting not handled by ClangFormat

#### Control flow constructs

Single line statements should be avoided in all cases. Use of brackets is
mandatory for all control flow constructs (e.g. `if`, `for`, `while`, ...).

#### Variable declarations

C++ supports declaring / defining multiple variables using a single
_type-specifier_. However, this is often very confusing as references and
pointers exhibit strange behavior:

```c++
template <typename T> using pointer = T *;

int *        x, y;  // x is a pointer, y is not
pointer<int> x, y;  // both x and y are pointers
```

For this reason, __always__ declare each variable on a separate line, with its
own _type-specifier_.

### CMake coding style

#### Whitespaces

All alignment in CMake files should use four spaces. The gersemi pre-commit
hook formats CMake files.

#### Use of macros vs functions

Macros in CMake do not have a scope. This means that any variable set in this
macro will be available to the whole project. In contrast, functions in CMake
have local scope and therefore all set variables are local only. In general,
wrap all piece of algorithms using temporary variables in a function and use
macros to propagate variables to the whole project.

#### Naming style

All Ginkgo specific variables should be prefixed with a `GINKGO_` and all
functions by `ginkgo_`.


## Helper scripts

To facilitate easy development within Ginkgo and to encourage coders and
scientists who do not want get bogged down by the details of the Ginkgo library,
but rather focus on writing the algorithms and the kernels, Ginkgo provides the
developers with a few helper scripts.

### Create a new algorithm

A `create_new_algorithm.sh` script in `dev_tools/scripts/` is available for
developers to facilitate easy addition of new algorithms. The options it
provides can be queried with

```sh
dev_tools/scripts/create_new_algorithm.sh --help
```
The main objective of this script is to add files and boiler plate code for the
new algorithm using a model and an instance of that model. For example, models
can be any one of `factorization`, `matrix`, `preconditioner` or `solver`. For
example to create a new solver named `my_solver` similar to `gmres`, you would
set the `ModelType` to `solver` and set the `ModelName` to `gmres`. This would
duplicate the core algorithm and kernels of the `gmres` algorithm and replace
the naming to `my_solver`. Additionally, all the kernels of the new `my_solver`
are marked as `GKO_NOT_IMPLEMENTED`. For easy navigation and `.txt` file is created
in the folder where the script is run, which lists all the TODO's. These TODO's can
also be found in the corresponding files.

The script only copies the files of the model from `core`, `reference`, `omp`,
`cuda`, `hip` and `dpcpp`. Kernels and tests in `common/` and `test/` (for
`gmres`, `common/unified/solver/gmres_kernels.cpp` and
`test/solver/gmres_kernels.cpp`) have to be copied by hand.

### Converting CUDA code to HIP code
Most kernels for CUDA and HIP are shared in `common/cuda_hip`, so they need no
conversion. For the remaining CUDA-only code, we provide a `cuda2hip` script
that converts `cuda` kernel code into `hip` kernel code.
Internally, this script calls the [`hipify` script](https://github.com/ROCm/HIPIFY) provided by HIP, converting the CUDA syntax
to HIP syntax. Additionally, it also automatically replaces the instances of
CUDA with HIP as appropriate. Hence, this script can be called on a Ginkgo CUDA
file. You can find this script in the `dev_tools/scripts/` folder. It expects
`hipify-perl` at `/opt/rocm/hip/bin/hipify-perl`; change `HIPIFY` at the top of
the script if it is installed elsewhere.


## Writing Tests

Ginkgo uses the [GTest framework](https://github.com/google/googletest) for the
unit test framework within Ginkgo. Writing good tests are extremely important to
verify the functionality of the new code and to make sure that none of the
existing code has been broken. [TESTING.md](TESTING.md) describes how to run
the tests.

### Testing know-how

* GTest provides a [comprehensive
  documentation](https://google.github.io/googletest/primer.html)
  of the functionality available within Gtest.
* Reduce code duplication with [Testing Fixtures,
  `TEST_F`](https://google.github.io/googletest/primer.html#same-data-multiple-tests)
* Write templated tests using
  [`TYPED_TEST`](https://google.github.io/googletest/advanced.html#typed-tests).
* `core/test/utils/assertions.hpp` has assertions for Ginkgo objects, such as
  `GKO_ASSERT_MTX_NEAR`, `GKO_ASSERT_MTX_EQ_SPARSITY` and
  `GKO_ASSERT_ARRAY_EQ`, and `core/test/utils/matrix_generator.hpp` generates
  random matrices.
* In CMake, `ginkgo_create_test` adds a plain C++ test, as used in `core` and
  `reference`, and `ginkgo_create_common_test` adds a test in `test/` for every
  backend that is built.

### Some general rules.

* Unit tests must follow the [KISS
  principle](https://en.wikipedia.org/wiki/KISS_principle).
* Unit tests must follow the [AAA](http://wiki.c2.com/?ArrangeActAssert)
  pattern, and a single blank line must appear between consecutive "A" sections.

### Writing tests for kernels

* Reference kernels, kernels on the `ReferenceExecutor`, are meant to be single
  threaded reference implementations. Therefore, tests for reference kernels
  need to be performed with data that can be as small as possible. For example,
  matrices lesser than 5x5 are acceptable. This allows the reviewers to verify
  the results for exactness with tools such as MATLAB.
* OpenMP, CUDA, HIP and DPC++ kernels have to be tested against the reference
  kernels. These tests live in `test/` and use the `CommonTestFixture` from
  `test/utils/common_fixture.hpp`, which provides the reference executor and
  the executor of the backend. Data for the tests of these kernels can be
  generated in the test files using helper functions or read from the matrix
  files in `matrices/test` (through the `gko::matrices::location_*` paths). In
  particular for CUDA, HIP and DPC++ the data size should be at least bigger
  than the architecture's warp size to ensure there is no corner case in the
  kernels.


## Documentation style

Documentation uses standard Doxygen.

### Command prefix: `@` for Doxygen, `\` for math

Doxygen accepts both `\cmd` and `@cmd` and treats them identically. Ginkgo
uses the at-sign for all Doxygen commands (`@brief`, `@param`, `@tparam`,
`@return`, `@note`, `@ingroup`, `@ref`, ...) and reserves the backslash for
the LaTeX formula delimiters `\f$ ... \f$` and `\f[ ... \f]`.

Keeping the two apart means that the prefix tells you what you are looking at:
`@` introduces Doxygen structure, `\` introduces LaTeX. It also keeps a formula
visually consistent with the math it contains, as in
`\f$\alpha \frac{a}{b}\f$`.

###  Developer targeted notes

Make use of `@internal` doxygen tag. This can be used for any comment which is
not intended for users, but is useful to better understand a piece of code.

### Whitespaces

#### After named tags such as `@param foo`

The documentation tags which use an additional name should be followed by two
spaces in order to better distinguish the text from the doxygen tag. It is also
possible to use a line break instead.

### Documenting examples

There are two main steps:

1. First, you can just copy over the
   [`doc/`](https://github.com/ginkgo-project/ginkgo/tree/develop/examples/simple-solver)
   folder (you can copy it from the example most relevant to you) and adapt your
   example names and such, then you can modify the actual documentation.
+ In `tooltip`: A short description of the example.
+ In `short-intro`: The name of the example.
+ In `results.dox`: Run the example and write the output you get.
+ In `kind`: The kind of the example. For different kinds see [the
  documentation](https://gko-project.org/examples/).
  Examples can be of `basic`, `techniques`, `logging`, `stopping-criteria`,
  `preconditioners`, `mixed-precision`, `distributed` or
  `batched-functionality`. If your example does not fit any of these
  categories, feel free to create one.
+ In `intro.dox`: You write an explanation of your code with some introduction
  similar to what you see in an existing example most relevant to you.
+ In `builds-on`: You write the examples it builds on.

2. You also need to modify the
   [examples.hpp.in](https://github.com/ginkgo-project/ginkgo/blob/develop/doc/examples/examples.hpp.in)
   file. You add the name of the example in the main section and in the section
   that you specified in the `doc/kind` file in the example documentation.

3. Add the example to `EXAMPLES_LIST` in `examples/CMakeLists.txt`, or to
   `EXAMPLES_EXEC_LIST` if it runs without arguments. The examples in
   `EXAMPLES_EXEC_LIST` are also run as tests, which compare their output with
   the output in `results.dox`, ignoring all numbers.


## Other programming comments

### C++ standard stream objects

These are global objects and are shared inside the same translation unit.
Therefore, whenever its state or formatting is changed (e.g. using `std::hex` or
floating point formatting) inside library code, make sure to restore the state
before returning the control to the user. See this [stackoverflow
question](https://stackoverflow.com/questions/2273330/restore-the-state-of-stdcout-after-manipulating-it)
for examples on how to do it correctly. This is extremely important for header
files.

### Warnings

Configure Ginkgo with `-DCMAKE_CXX_FLAGS=-Wpedantic` to see the pedantic
warnings, as most CI jobs do, and avoid adding new warnings.

### Avoiding circular dependencies

To facilitate finding circular dependencies issues (see [Using library
classes](#using-library-classes) for more details), the GitLab CI job
`no-circular-deps` builds Ginkgo with `-DGINKGO_CHECK_CIRCULAR_DEPS=ON`. Note
that this is not enough to guarantee with 100% accuracy that no circular
dependency is present, as some incorrect dependencies only show up with
specific compilers.
