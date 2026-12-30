// Minimal TP4 allreduce kernel test: 4 devices, concurrent launches,
// verify sync[0]==1 and flags published, and summed output.
#include "l0_runtime.hpp"
#include <cstdio>
#include <cstring>
#include <vector>
#include <memory>
#include <thread>
#include <atomic>

using namespace xe2;

int main(int argc, char** argv) {
    const char* kdir = argc > 1 ? argv[1] : "kernels";
    const int M = 1, D = 6656;
    const int tp = 4;
    const size_t epoch_bytes = ((size_t)M * D * sizeof(uint16_t) + 65535) & ~65535ULL;
    const int slot_stride = (int)(epoch_bytes / sizeof(uint16_t));

    std::vector<std::unique_ptr<L0Runtime>> rts;
    rts.push_back(std::make_unique<L0Runtime>(0, nullptr));
    for (int r = 1; r < tp; ++r)
        rts.push_back(std::make_unique<L0Runtime>(r, rts[0]->context_));

    std::vector<void*> recv_slab(tp), flags_dev(tp), sync_dev(tp);
    std::vector<void*> bufs_dev(tp), flags_arr_dev(tp);
    for (int r = 0; r < tp; ++r) {
        recv_slab[r] = rts[r]->alloc_device_peer((size_t)2 * tp * epoch_bytes, 4096);
        flags_dev[r] = rts[r]->alloc_device_peer(64, 64);
        sync_dev[r]  = rts[r]->alloc_device_peer(256, 64);
        bufs_dev[r]  = rts[r]->alloc_device_peer((size_t)tp * sizeof(uint64_t), 64);
        flags_arr_dev[r] = rts[r]->alloc_device_peer((size_t)tp * sizeof(uint64_t), 64);
        rts[r]->memset_zero(flags_dev[r], 64);
        rts[r]->memset_zero(sync_dev[r], 256);
    }
    for (int r = 0; r < tp; ++r) {
        uint64_t bufs[4], fl[4];
        for (int q = 0; q < tp; ++q) {
            bufs[q] = reinterpret_cast<uint64_t>(recv_slab[q]);
            fl[q]   = reinterpret_cast<uint64_t>(flags_dev[q]);
        }
        rts[r]->h2d(bufs_dev[r], bufs, (size_t)tp * sizeof(uint64_t));
        rts[r]->h2d(flags_arr_dev[r], fl, (size_t)tp * sizeof(uint64_t));
        rts[r]->sync();
        for (int q = 0; q < tp; ++q) {
            ze_check(zeContextMakeMemoryResident(rts[r]->context_, rts[r]->device_,
                                                 recv_slab[q], (size_t)2 * tp * epoch_bytes),
                     "resident recv");
            ze_check(zeContextMakeMemoryResident(rts[r]->context_, rts[r]->device_,
                                                 flags_dev[q], 64),
                     "resident flags");
        }
    }

    std::vector<ze_kernel_handle_t> k(tp);
    std::vector<void*> local(tp);
    for (int r = 0; r < tp; ++r) {
        auto mod = rts[r]->load_module(kdir, "muse_glimmer_ops_decode128");
        k[r] = rts[r]->get_kernel(mod, "mg_tp4_ar_p2p_bf16");
        std::vector<uint16_t> host_in((size_t)M * D);
        for (size_t i = 0; i < host_in.size(); ++i) {
            float v = (float)(r + 1);
            uint32_t b;
            std::memcpy(&b, &v, 4);
            host_in[i] = (uint16_t)(b >> 16);
        }
        local[r] = rts[r]->alloc_device((size_t)M * D * sizeof(uint16_t));
        rts[r]->h2d(local[r], host_in.data(), (size_t)M * D * sizeof(uint16_t));
        rts[r]->sync();
    }

    std::atomic<int> go{0};
    std::vector<std::thread> ths;
    for (int r = 0; r < tp; ++r) {
        ths.emplace_back([&, r] {
            while (go.load() == 0) std::this_thread::yield();
            rts[r]->launch(k[r], (uint32_t)M, 1, 1, 256, 1, 1,
                           local[r], bufs_dev[r], flags_arr_dev[r], sync_dev[r],
                           r, tp, M, D, slot_stride);
        });
    }
    go.store(1);
    for (auto& t : ths) t.join();

    for (int r = 0; r < tp; ++r) {
        rts[r]->sync();
        uint32_t sync_dbg[33] = {};
        rts[r]->d2h(sync_dbg, sync_dev[r], 33 * sizeof(uint32_t));
        uint32_t flags_dbg[4] = {};
        rts[r]->d2h(flags_dbg, flags_dev[r], 4 * sizeof(uint32_t));
        std::vector<uint16_t> out((size_t)M * D);
        rts[r]->d2h(out.data(), local[r], (size_t)M * D * sizeof(uint16_t));
        std::fprintf(stderr, "rank %d sync[0]=%u sync[8]=%u sync[16]=%u sync[32]=%u flags=%u %u %u %u out[0]=%u (expect 10.0 bf16=0x4120)\n",
                     r, sync_dbg[0], sync_dbg[8], sync_dbg[16], sync_dbg[32],
                     flags_dbg[0], flags_dbg[1], flags_dbg[2], flags_dbg[3],
                     (unsigned)out[0]);
    }
    return 0;
}
