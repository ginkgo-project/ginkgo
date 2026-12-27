# Summary
<!-- (Mandatory) short summary of this PR. -->

# Details
<!-- (Optional) more details about the PR. -->

# Reminders
<!-- For developers and reviewers because most of them are not checked
automatically.

Ensure you have set up the pre-commit and the corresponding pre-commit hook.
Use `pre-commit run --from-ref origin/develop --to-ref HEAD` to ensure the
branch changes compared to origin/develop are formatted through pre-commit.

Also, check `CONTRIBUTING.md` and
<https://gko-project.org/user-guide/how-to/contributing/index.html>
regarding Ginkgo's naming scheme, whitespace, and other code formatting
not handled by ClangFormat.

Please delete the irrelevant entries in the following.
-->
## Creating/Modifying classes
- [ ] have tests and entries in `test/test_install/test_install.cpp`
- [ ] If it is a `LinOpFactory`:
  - add the corresponding key in `core/config/registry.cpp:generate_config_map`
  - add `LinOpFactoryType` entry in `core/config/config_helper.hpp`
  - add test in `core/test/config`
- [ ] If any changes are introduced in LinOpFactory parameters, add the changes
      into the corresponding parse function
## Creating/Modifying functions
- [ ] have the corresponding tests
## Introducing new files
- [ ] ensure they are added in corresponding CMakeLists.txt
## Creating/Modifying kernels
- [ ] have the corresponding entries in
      `core/device_hooks/<component>_kernels.inc.cpp`
- [ ] check whether the changes are also required for other backends
## Implementing a new feature, performance improvement, or bug fix
- [ ] if you are a new contributor, add yourself into `contributors.txt` with
      `LastName FirstName <email> affiliation` in alphabetical order
- [ ] for user-visible changes, add an entry to the wiki changelog or
      provide a description a maintainer can add to the changelog
- [ ] (optional) mention and link related issues and related PRs
