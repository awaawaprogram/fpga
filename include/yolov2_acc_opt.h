#ifndef YOLOV2_ACC_OPT_H
#define YOLOV2_ACC_OPT_H

#include <atomic>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <mutex>

// FPGA 2コア分の状態を保持するための定数
constexpr std::size_t kYoloFpgaCores = 2;

// 共有リソースの初期化を制御するフラグ
inline std::atomic<bool> g_weights_loaded[kYoloFpgaCores]{false, false};
inline std::mutex g_weight_mutex;

// 再利用できるワークバッファ
inline float* g_region_buffer[kYoloFpgaCores] = {nullptr, nullptr};
inline float* g_region_buffer2[kYoloFpgaCores] = {nullptr, nullptr};
inline std::atomic<bool> g_buffers_allocated[kYoloFpgaCores]{false, false};

inline void yolov2_hls_ps_opt(
    std::size_t core_id,
    network *net,
    float *input,
    unsigned long long yolo2_base_addr,
    unsigned long long mem_base,
    unsigned long long weight_base,
    unsigned long long beta_base,
    int input_width,
    int input_height
)
{
    if (core_id >= kYoloFpgaCores) {
        core_id = kYoloFpgaCores - 1;
    }

    if (!g_weights_loaded[core_id].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(g_weight_mutex);
        if (!g_weights_loaded[core_id].load(std::memory_order_relaxed)) {
            copy_file2mem("weights_reorg.bin", 202190208, weight_base);
            copy_file2mem("bias.bin", 41504, beta_base);
            g_weights_loaded[core_id].store(true, std::memory_order_release);
        }
    }

    if (!g_buffers_allocated[core_id].load(std::memory_order_acquire)) {
        std::lock_guard<std::mutex> lock(g_weight_mutex);
        if (!g_buffers_allocated[core_id].load(std::memory_order_relaxed)) {
            g_region_buffer[core_id] =
                static_cast<float*>(calloc(14*14*64 + 2048, sizeof(float)));
            if (!g_region_buffer[core_id]) {
                file_error("region_buffer allocation failed\n");
            }
            g_region_buffer2[core_id] =
                static_cast<float*>(calloc(7*7*256 + 2048, sizeof(float)));
            if (!g_region_buffer2[core_id]) {
                file_error("region_buffer2 allocation failed\n");
            }
            g_buffers_allocated[core_id].store(true, std::memory_order_release);
        }
    }

    float *region_buffer = g_region_buffer[core_id];
    float *region_buffer2 = g_region_buffer2[core_id];

    int weight_offset[32] = {864, 18432, 73728, 8192, 73728,
        294912, 32768, 294912, 1179648, 131072, 1179648, 131072,
        1179648, 4718592, 524288, 4718592, 524288, 4718592, 9437184,
        9437184, 32768, 11796480, 40960, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    int beta_offset[32] = {32, 64, 128, 64, 128, 256, 128, 256, 512, 256, 512, 256, 512, 1024,
        512, 1024, 512, 1024, 1024, 1024, 64, 1024, 40, 0, 0, 0, 0, 0, 0, 0, 0, 0};

    unsigned int in_ptr[32];
    unsigned int out_ptr[32];
    generate_iofm_offset(in_ptr, out_ptr, mem_base, net);

    copy_mem2dev(
        reinterpret_cast<uint8_t *>(input),
        static_cast<size_t>(input_width) * input_height * 3 * sizeof(float),
        in_ptr[0]
    );

    int woffset = 0;
    int boffset = 0;
    int offset_index = 0;
    int TR, TC, TM, TN;
    int TRow, TCol;
    int output_w, output_h;
    int NToy, NTox, NTof, NTcomb, NTif;
    uint8_t lmode;
    int NTcomb_l;

    for (int i = 0; i < net->n; ++i) {
        layer l = net->layers[i];
        switch (l.type) {
        case CONVOLUTIONAL:
            output_w = (l.w - l.size + 2 * l.pad) / l.stride + 1;
            output_h = (l.h - l.size + 2 * l.pad) / l.stride + 1;
            assert((IB_HxW / l.size) >= l.size);
            TC = MIN(((IB_HxW / l.size - l.size) / l.stride + 1), output_w);
            TC = MIN(TrxTc, TC);
            TCol = (TC - 1) * l.stride + l.size;
            TR = MIN(((IB_HxW / TCol - l.size) / l.stride + 1), output_h);
            TR = MIN(TR, TrxTc / TC);
            TRow = (TR - 1) * l.stride + l.size;
            TM = MIN(l.n, Tm);
            TN = MIN(l.c, Tn);
            NToy = ceil(output_h * 1.0f / TR);
            NTox = ceil(output_w * 1.0f / TC);
            NTof = ceil(l.n * 1.0f / TM);
            NTcomb = NToy * NTox * NTof;
            NTif = ceil(l.c * 1.0f / TN);
            if (NTif == 1) {
                lmode = 0;
                NTcomb_l = NTcomb + 2;
            } else {
                lmode = 1;
                NTcomb_l = NTcomb + 1;
            }
            YOLO2_FPGA(
                yolo2_base_addr, weight_base, beta_base,
                in_ptr[i], out_ptr[i], woffset, boffset,
                l.c, l.n, l.size,
                l.stride, l.w, l.h, output_w, output_h, l.pad,
                l.activation == LEAKY ? 1 : 0,
                TM, TN, TR, TC,
                NToy, NTox, NTof, NTcomb, NTif, lmode, NTcomb_l, 0
            );

            woffset += weight_offset[offset_index];
            boffset += beta_offset[offset_index];
            ++offset_index;
            break;
        case MAXPOOL:
            output_w = l.out_h;
            output_h = l.out_w;
            assert((IB_HxW / l.size) >= l.size);
            TC = MIN(((IB_HxW / l.size - l.size) / l.stride + 1), output_w);
            TC = MIN(TrxTc, TC);
            TCol = (TC - 1) * l.stride + l.size;
            TR = MIN(((IB_HxW / TCol - l.size) / l.stride + 1), output_h);
            TR = MIN(TR, TrxTc / TC);
            TRow = (TR - 1) * l.stride + l.size;
            TM = MIN(Tm, Tn);
            TM = MIN(l.c, TM);
            NToy = ceil(output_h * 1.0f / TR);
            NTox = ceil(output_w * 1.0f / TC);
            NTof = ceil(l.c * 1.0f / TM);
            NTcomb = NToy * NTox * NTof;
            NTif = 1;
            if (NTif == 1) {
                lmode = 0;
                NTcomb_l = NTcomb + 2;
            } else {
                lmode = 1;
                NTcomb_l = NTcomb + 1;
            }
            YOLO2_FPGA(
                yolo2_base_addr, weight_base, beta_base,
                in_ptr[i], out_ptr[i], woffset, boffset,
                l.c, l.c, l.size,
                l.stride, l.w, l.h, output_w, output_h, 0,
                0, TM, TM, TR, TC,
                NToy, NTox, NTof, NTcomb, NTif, lmode, NTcomb_l, 1
            );
            break;
        case REORG: {
            output_w = 14;
            output_h = 32 * 7;
            copy_dev2mem(reinterpret_cast<uint8_t *>(region_buffer), 14 * 14 * 64 * 4, in_ptr[i]);
            int left_byte = out_ptr[i] & 0x1FFF;
            reorg_cpu(region_buffer, output_w, output_h, 4, 2, region_buffer2 + left_byte / 4);
            copy_mem2dev(reinterpret_cast<uint8_t *>(region_buffer2), 7 * 7 * 256 * 4 + left_byte, out_ptr[i] / 0x1000 * 0x1000);
            break;
        }
        case ROUTE: {
            int j;
            for (j = 0; j < l.n; ++j) {
                (void)l.input_layers[j];
            }
            break;
        }
        case REGION: {
            int left_byte = in_ptr[i] & 0x1FFF;
            copy_dev2mem(reinterpret_cast<uint8_t *>(region_buffer), (7 * 7 * 40 * 4 + 1024) / 1024 * 1024, in_ptr[i]);
            forward_region_layer(l, region_buffer);
            break;
        }
        default:
            printf("Unsupported layer type %d\n", l.type);
            break;
        }
    }
}

#endif // YOLOV2_ACC_OPT_H
