# Owen's notes

## Env setup on rusty

```
module load python
module load suite-sparse
python -m venv ./venv_cholespy
source venv_cholespy/bin/activate
```

## Building

Install build dependencies once:

```
pip install nanobind scikit-build-core
```

Build using the system SuiteSparse module (no git submodule needed):

```
SS=/mnt/sw/nix/store/p350zim5rs74piz46l23p58vrhjsyyfq-suite-sparse-7.8.3
pip install --no-build-isolation -ve . \
  -C cmake.define.USE_SYSTEM_SUITESPARSE=ON \
  -C cmake.define.CMAKE_PREFIX_PATH="$SS/lib64/cmake"
```

The `USE_SYSTEM_SUITESPARSE=ON` CMake option was added to `CMakeLists.txt` to support this workflow.
It skips the bundled `ext/suitesparse-metis-for-windows` submodule and uses `find_package(CHOLMOD)` instead.

Re-run the same `pip install` command after editing any C++ source files.
Add `-C cmake.define.CMAKE_BUILD_TYPE=Debug` for debug builds.
