#include <algorithm>
#include <chrono>
#include <cstdint>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <limits>
#include <numeric>
#include <string>
#include <vector>

#include <oneapi/dpl/algorithm>
#include <oneapi/dpl/execution>
#include <sycl/sycl.hpp>

struct SortDump {
  int32_t version = 0;
  int32_t dim = 0;
  int32_t npart = 0;
  int32_t nx = 0;
  int32_t ny = 0;
  int32_t nz = 0;
  int32_t rank = 0;
  int32_t species = 0;

  std::vector<int32_t> indx, indy, indz;
  std::vector<float> px, py, pz, pvx, pvy, pvz, pq;
};

template <typename T>
static void read_vec(std::ifstream &in, std::vector<T> &v) {
  in.read(reinterpret_cast<char *>(v.data()), static_cast<std::streamsize>(sizeof(T) * v.size()));
  if (!in) {
    throw std::runtime_error("Failed to read vector payload");
  }
}

static SortDump load_dump(const std::string &path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    throw std::runtime_error("Failed to open input file: " + path);
  }

  char magic[8];
  in.read(magic, 8);
  if (!in || std::string(magic, 8) != "DHSORT1 ") {
    throw std::runtime_error("Invalid dump magic (expected DHSORT1 )");
  }

  SortDump d;
  in.read(reinterpret_cast<char *>(&d.version), sizeof(int32_t));
  in.read(reinterpret_cast<char *>(&d.dim), sizeof(int32_t));
  in.read(reinterpret_cast<char *>(&d.npart), sizeof(int32_t));
  in.read(reinterpret_cast<char *>(&d.nx), sizeof(int32_t));
  in.read(reinterpret_cast<char *>(&d.ny), sizeof(int32_t));
  in.read(reinterpret_cast<char *>(&d.nz), sizeof(int32_t));
  in.read(reinterpret_cast<char *>(&d.rank), sizeof(int32_t));
  in.read(reinterpret_cast<char *>(&d.species), sizeof(int32_t));
  if (!in) {
    throw std::runtime_error("Failed to read dump header");
  }
  if (d.version != 1) {
    throw std::runtime_error("Unsupported dump version: " + std::to_string(d.version));
  }
  if (d.npart <= 0) {
    throw std::runtime_error("Invalid npart in dump");
  }

  d.indx.resize(d.npart);
  d.indy.resize(d.npart, 1);
  d.indz.resize(d.npart, 1);
  d.px.resize(d.npart);
  d.py.resize(d.npart, 0.0f);
  d.pz.resize(d.npart, 0.0f);
  d.pvx.resize(d.npart);
  d.pvy.resize(d.npart);
  d.pvz.resize(d.npart);
  d.pq.resize(d.npart);

  read_vec(in, d.indx);
  if (d.dim >= 2) read_vec(in, d.indy);
  if (d.dim == 3) read_vec(in, d.indz);
  read_vec(in, d.px);
  if (d.dim >= 2) read_vec(in, d.py);
  if (d.dim == 3) read_vec(in, d.pz);
  read_vec(in, d.pvx);
  read_vec(in, d.pvy);
  read_vec(in, d.pvz);
  read_vec(in, d.pq);

  return d;
}

static std::vector<int32_t> build_keys(const SortDump &d) {
  const int32_t ix0 = *std::min_element(d.indx.begin(), d.indx.end());
  const int32_t iy0 = *std::min_element(d.indy.begin(), d.indy.end());
  const int32_t iz0 = *std::min_element(d.indz.begin(), d.indz.end());

  std::vector<int32_t> keys(d.npart);
  for (int i = 0; i < d.npart; ++i) {
    int32_t key = d.indx[i] - ix0;
    if (d.dim >= 2) key += d.nx * (d.indy[i] - iy0);
    if (d.dim == 3) key += d.nx * d.ny * (d.indz[i] - iz0);
    keys[i] = key;
  }
  return keys;
}

static void print_device_info(const sycl::queue &q) {
  auto dev = q.get_device();
  std::cout << "device      = " << dev.get_info<sycl::info::device::name>() << "\n";
  std::cout << "vendor      = " << dev.get_info<sycl::info::device::vendor>() << "\n";
  std::cout << "driver      = " << dev.get_info<sycl::info::device::driver_version>() << "\n";
}

static std::string backend_name(const sycl::backend b) {
  switch (b) {
    case sycl::backend::opencl: return "opencl";
    case sycl::backend::ext_oneapi_level_zero: return "level_zero";
    case sycl::backend::ext_oneapi_cuda: return "cuda";
    case sycl::backend::ext_oneapi_hip: return "hip";
    case sycl::backend::all: return "all";
    default: return "unknown";
  }
}

static std::string dev_type_name(const sycl::info::device_type t) {
  switch (t) {
    case sycl::info::device_type::cpu: return "cpu";
    case sycl::info::device_type::gpu: return "gpu";
    case sycl::info::device_type::accelerator: return "accelerator";
    case sycl::info::device_type::host: return "host";
    case sycl::info::device_type::custom: return "custom";
    case sycl::info::device_type::automatic: return "automatic";
    case sycl::info::device_type::all: return "all";
    default: return "unknown";
  }
}

static void print_sycl_inventory() {
  const auto plats = sycl::platform::get_platforms();
  std::cout << "--- SYCL Inventory ---\n";
  std::cout << "platform_count = " << plats.size() << "\n";
  for (size_t p = 0; p < plats.size(); ++p) {
    const auto &plat = plats[p];
    std::cout << "platform[" << p << "].name    = " << plat.get_info<sycl::info::platform::name>() << "\n";
    std::cout << "platform[" << p << "].vendor  = " << plat.get_info<sycl::info::platform::vendor>() << "\n";
    std::cout << "platform[" << p << "].version = " << plat.get_info<sycl::info::platform::version>() << "\n";
    std::cout << "platform[" << p << "].backend = " << backend_name(plat.get_backend()) << "\n";

    const auto devs = plat.get_devices();
    std::cout << "platform[" << p << "].device_count = " << devs.size() << "\n";
    for (size_t d = 0; d < devs.size(); ++d) {
      const auto &dev = devs[d];
      std::cout << "  device[" << d << "].name   = " << dev.get_info<sycl::info::device::name>() << "\n";
      std::cout << "  device[" << d << "].vendor = " << dev.get_info<sycl::info::device::vendor>() << "\n";
      std::cout << "  device[" << d << "].type   = " << dev_type_name(dev.get_info<sycl::info::device::device_type>()) << "\n";
    }
  }
}

int main(int argc, char **argv) {
  try {
    if (argc < 2) {
      std::cerr << "Usage: sort_bench_onedpl <sort_input.bin> [repeats] [warmup]\n";
      return 1;
    }
    const std::string input = argv[1];
    const int repeats = (argc >= 3) ? std::max(1, std::stoi(argv[2])) : 20;
    const int warmup = (argc >= 4) ? std::max(0, std::stoi(argv[3])) : 2;

    SortDump d = load_dump(input);
    std::vector<int32_t> base_keys = build_keys(d);

    print_sycl_inventory();
    sycl::queue q(sycl::gpu_selector_v);
    auto policy = oneapi::dpl::execution::make_device_policy(q);

    std::cout << "--- oneDPL Sort Benchmark Dataset ---\n";
    std::cout << "dim         = " << d.dim << "\n";
    std::cout << "npart       = " << d.npart << "\n";
    std::cout << "grid dims   = " << d.nx << " " << d.ny << " " << d.nz << "\n";
    std::cout << "rank        = " << d.rank << "\n";
    std::cout << "species     = " << d.species << "\n";
    std::cout << "repeats     = " << repeats << "\n";
    std::cout << "warmup      = " << warmup << "\n";
    print_device_info(q);

    // USM working buffers
    int32_t *keys = sycl::malloc_device<int32_t>(d.npart, q);
    int32_t *perm = sycl::malloc_device<int32_t>(d.npart, q);
    int32_t *idx_sorted = sycl::malloc_device<int32_t>(d.npart, q);
    float *px_sorted = sycl::malloc_device<float>(d.npart, q);

    if (!keys || !perm || !idx_sorted || !px_sorted) {
      std::cerr << "USM allocation failed\n";
      return 2;
    }

    auto bench = [&](const std::string &name, bool stable, bool with_gather) {
      double total_ms = 0.0;
      double checksum = 0.0;

      for (int it = 0; it < warmup + repeats; ++it) {
        q.memcpy(keys, base_keys.data(), sizeof(int32_t) * d.npart);
        q.parallel_for(sycl::range<1>(static_cast<size_t>(d.npart)), [=](sycl::id<1> tid) {
           perm[tid] = static_cast<int32_t>(tid[0]);
        });
        q.wait();

        const auto t0 = std::chrono::high_resolution_clock::now();
        if (stable) {
          oneapi::dpl::stable_sort(policy, perm, perm + d.npart, [=](int32_t a, int32_t b) {
            return keys[a] < keys[b];
          });
        } else {
          oneapi::dpl::sort(policy, perm, perm + d.npart, [=](int32_t a, int32_t b) {
            return keys[a] < keys[b];
          });
        }
        q.wait();

        if (with_gather) {
          int32_t *indx_dev = sycl::malloc_device<int32_t>(d.npart, q);
          float *px_dev = sycl::malloc_device<float>(d.npart, q);
          q.memcpy(indx_dev, d.indx.data(), sizeof(int32_t) * d.npart);
          q.memcpy(px_dev, d.px.data(), sizeof(float) * d.npart);
          q.parallel_for(sycl::range<1>(static_cast<size_t>(d.npart)), [=](sycl::id<1> tid) {
             const int i = static_cast<int>(tid[0]);
             const int p = perm[i];
             idx_sorted[i] = indx_dev[p];
             px_sorted[i] = px_dev[p];
          });
          q.wait();
          sycl::free(indx_dev, q);
          sycl::free(px_dev, q);
        }

        const auto t1 = std::chrono::high_resolution_clock::now();
        const double ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
        if (it >= warmup) total_ms += ms;
      }

      // lightweight checksum from sorted permutation
      std::vector<int32_t> perm_host(64);
      q.memcpy(perm_host.data(), perm, sizeof(int32_t) * 64).wait();
      for (int i = 0; i < 64; ++i) checksum += static_cast<double>(perm_host[i]);

      std::cout << "variant= " << name
                << " avg_ms= " << std::fixed << std::setprecision(3) << (total_ms / repeats)
                << " checksum= " << checksum << "\n";
    };

    bench("onedpl_sort_perm", false, false);
    bench("onedpl_stable_sort_perm", true, false);
    bench("onedpl_sort_perm_plus_gather", false, true);

    sycl::free(keys, q);
    sycl::free(perm, q);
    sycl::free(idx_sorted, q);
    sycl::free(px_sorted, q);
    return 0;
  } catch (const std::exception &e) {
    std::cerr << "ERROR: " << e.what() << "\n";
    return 3;
  }
}
