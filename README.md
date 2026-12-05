# sorting-bench-gpu

Standalone GPU sorting benchmark repo extracted from dHybridR.

## Contents
- `src/sort_bench_gpu.f90`: OpenMP-offload GPU sorting variants (two-pass, fused scatter, radix)
- `src/sort_bench_onedpl.cpp`: oneDPL/SYCL permutation-sort benchmark
- `data/`: place `sort_input_rank*.bin` input dumps here

## Build (NVHPC)
```bash
module purge
ml nvidia/25.3 cuda/12.8 phdf5/2.0.0
cmake -S . -B build -DCMAKE_Fortran_COMPILER=nvfortran -DCMAKE_CXX_COMPILER=nvc++
cmake --build build -j 8
```

## Build (Intel oneAPI, including oneDPL target)
```bash
module purge
ml intel/25.1 impi/21.15 phdf5/1.14.6
cmake -S . -B build -DCMAKE_Fortran_COMPILER=ifx -DCMAKE_CXX_COMPILER=icpx -DBUILD_ONEDPL=ON
cmake --build build -j 8
```

## Run
```bash
./build/sort_bench_gpu data/sort_input_rank000000_sp001.bin 20 2
./build/sort_bench_onedpl data/sort_input_rank000000_sp001.bin 20 2   # when built
```

## Notes
- NVHPC default offload target is set to `-gpu=ccall`.
- Override target with `-DOMP_TARGET_OFFLOAD_FLAGS="-gpu=cc120"` (or similar) at configure time.
- `sort_bench_onedpl` requires Intel oneAPI/IntelLLVM (`oneapi/dpl` headers + SYCL runtime).
- The `!$omp atomic capture` blocks are written capture-old-then-update on purpose: ifx compiles the update-then-capture form into a slow compare-and-swap loop on Intel GPUs (see https://github.com/Migelo/ifx-omp-atomic-capture).
