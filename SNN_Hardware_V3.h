#pragma once
#include <iostream>
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <fstream>
#include "model_data.h"

using namespace std;

constexpr int A_D = 8;  // 8 Timesteps
constexpr int A_H = 8;  // 8 Output Channels per Vector
constexpr int A_W = 8;  // 8 Input Channels (8 SRAM Banks)
constexpr int max_WeightVector_per_bank = 256; 
constexpr int max_ic_per_spike_rf = 2048; // Đủ chứa K(201) * Cin(8) = 1608 cho Output Stationary
constexpr int N = 4;    // Cửa số tìm kiếm của Load Balancer
constexpr int NUM_CORES = 9; 

// =========================================================================
// Khối lưu trữ Spikes Cục bộ (Spike Register File)
// =========================================================================
struct SpikeRF {
    int in_pos_start = -1;
    char local_spike[max_ic_per_spike_rf][A_D] = {0};

    void reset_spike_rf(){
        for(int c = 0; c < max_ic_per_spike_rf; c++)
            for(int t = 0; t < A_D; t++)
                local_spike[c][t] = 0;
    }
};

// =========================================================================
// Thanh ghi Điện thế Màng (V_reg) - Sử dụng Rate Coding Accumulation
// =========================================================================
struct V_reg {
    int32_t RF[A_H] = {0};
    void reset() {
        for(int c = 0; c < A_H; c++) RF[c] = 0;
    }
};

struct WeightVector {
    int32_t w[A_H];
};

// =========================================================================
// SRAM Đa Băng (MultiBankMemory)
// =========================================================================
class MultiBankMemory {
private:
    WeightVector banks[A_W][max_WeightVector_per_bank];
    int weight_load_DRAM_to_SRAM_count = 0;

public:
    void load_weight_DRAM_to_SRAM(int oc_start, int K, int C_in_real, int C_in_model, int C_out, const int8_t* weight_array) {
        for (int c = 0; c < C_in_real; c++) {
            for (int k = 0; k < K; k++) {
                for (int oc = 0; oc < A_H && oc + oc_start < C_out; oc++) {
                    int local_addr = k; 
                    // C_in_real = 3: đang fix cứng do giá trị của input layer 1 (chưa phải trường hợp tổng quát)
                    int mapped_c = (C_in_real == 3 && C_in_model == 1) ? 0 : c; // mapped_c = 0, tái sử dụng weight cho layer 1 (C_in_model = 1) khi C_in_real = 3 - số channel đã được mở rộng
                    banks[c % A_W][local_addr].w[oc] = weight_array[(oc_start + oc) * (C_in_model * K) + mapped_c * K + k];
                }
            }
        }
        weight_load_DRAM_to_SRAM_count += K * C_in_real * A_H;
    }

    WeightVector get_WeightVector_from_SRAM(int bank_idx, int k_actual) {
        return banks[bank_idx][k_actual];
    }
};

// =========================================================================
// Khối tính toán MAC 3D (Computation Array 3D)
// =========================================================================
class ComputationArray3D {
private:
    V_reg v_reg;
    long long SOP_count = 0;

public:
    void compute_WA_one_cycle(
        WeightVector fetched_vectors[A_W],
        bool bank_busy[A_W],
        char spike_mask[A_W][A_D],
        bool is_negative[A_W])
    {
        for (int t = 0; t < A_D; t++) {
            for (int i = 0; i < A_W; i++) {
                if (bank_busy[i] && spike_mask[i][t]) {
                    SOP_count += A_H;
                    for (int oh = 0; oh < A_H; oh++) {
                        if (is_negative[i]) v_reg.RF[oh] -= fetched_vectors[i].w[oh]; // sign_map[i] == 1 => negative
                        else                v_reg.RF[oh] += fetched_vectors[i].w[oh];
                    }
                }
            }
        }
    }

    long long get_SOP_count() {return SOP_count;}
    void reset_v_reg() {v_reg.reset();}
    int32_t get_v_reg(int oh){return v_reg.RF[oh];}
};

// =========================================================================
// Khối Kéo dữ liệu khác Zero (Non-Zero Data Fetcher) - Áp dụng K-C Flattening
// =========================================================================
class NonZeroDataFetcher {
private:
    int cycle_count = 0;
    long long weight_load_SRAM_to_array_count = 0;
    long long non_zero_skip_count = 0;

public:
    unsigned long long generate_64_global_bitmap(
        const char local_spike_data[max_ic_per_spike_rf][A_D],
        int k_start, int valid_k, int C_in_real)
    {
        unsigned long long global_bitmap = 0;
        for (int k_offset = 0; k_offset < valid_k; k_offset++) {
            for (int c = 0; c < C_in_real; c++) {
                int idx = k_offset * 8 + c;
                int rf_idx = (k_start + k_offset) * 8 + c; 
                
                bool has_spike = false;
                for (int t = 0; t < A_D; t++) {
                    if (local_spike_data[rf_idx % max_ic_per_spike_rf][t]) {
                        has_spike = true; 
                        break;
                    }
                }
                if (has_spike) global_bitmap |= (1ULL << idx);
            }
        }
        return global_bitmap;
    }

    void split_global_to_local_bitmaps(unsigned long long global_bitmap, unsigned char bank_bitmaps[A_W]) {
        for (int i = 0; i < 64; i++) {
            if ((global_bitmap >> i) & 1) {
                int bank_id = i % A_W;
                int local_bit_idx = i / A_W;
                bank_bitmaps[bank_id] |= (1 << local_bit_idx);
            }
        }
    }

    int address_generator(unsigned char& local_bitmap) {
        if (!local_bitmap) return -1;
        int i = 0;
        while (!((local_bitmap >> i) & 1)) i++;
        local_bitmap &= ~(1 << i);
        return i;
    }

    void load_WeightVector_SRAM_to_array(
        int bank_idx, int borrow_idx, int k_offset, int k_start,
        MultiBankMemory& mem, WeightVector fetched_weights[A_W], 
        bool bank_busy[A_W], int fetched_rf_idx[A_W], bool is_negative[A_W],
        const vector<int8_t>& sign_map, int in_pos_start_block)
    {
        int k_actual = k_start + k_offset;
        fetched_weights[bank_idx] = mem.get_WeightVector_from_SRAM(borrow_idx, k_actual);
        weight_load_SRAM_to_array_count++;
        bank_busy[bank_idx] = true;
        
        int actual_c = borrow_idx;
        fetched_rf_idx[bank_idx] = k_actual * 8 + actual_c;
        
        int in_pos = in_pos_start_block + k_offset;
        is_negative[bank_idx] = (sign_map.size() > 0 && in_pos >= 0 && in_pos < sign_map.size() && sign_map[in_pos] == 1);
    }

    void load_balancer(
        unsigned char bank_bitmaps[A_W], int k_start, MultiBankMemory& mem,
        WeightVector fetched_weights[A_W], bool bank_busy[A_W], 
        int fetched_rf_idx[A_W], bool is_negative[A_W],
        const vector<int8_t>& sign_map, int in_pos_start_block)
    {
        int request[A_W];
        for (int i = 0; i < A_W; i++) request[i] = -1;

        for (int idle_bank = 0; idle_bank < A_W; idle_bank++) {
            if (!bank_busy[idle_bank]) {
                for (int n = 1; n <= N; n++) {
                    int neighbor = (idle_bank - n + A_W) % A_W;
                    if (bank_bitmaps[neighbor]) {
                        request[idle_bank] = neighbor;
                        break;
                    }
                }
            }
        }

        for (int idle_bank = 0; idle_bank < A_W; idle_bank++) {
            if (!bank_busy[idle_bank] && request[idle_bank] != -1) {
                int neighbor = request[idle_bank];
                if (bank_bitmaps[neighbor]) {
                    int k_offset = address_generator(bank_bitmaps[neighbor]);
                    load_WeightVector_SRAM_to_array(
                        idle_bank, neighbor, k_offset, k_start, mem, 
                        fetched_weights, bank_busy, fetched_rf_idx, 
                        is_negative, sign_map, in_pos_start_block);
                }
            }
        }
    }

    void fetch_data_and_compute(
        unsigned long long global_bitmap, int k_start, int valid_k,
        MultiBankMemory& mem, const char local_spike_data[max_ic_per_spike_rf][A_D],
        ComputationArray3D& arr3d, const vector<int8_t>& sign_map, int in_pos_start_block,
        bool ena_nz, bool ena_lb)
    {
        if (!ena_nz) {
            // Case 1: No NZ, No LB. Dense processing.
            // Xử lý tuần tự từng cycle cho toàn bộ valid_k
            for (int k_offset = 0; k_offset < valid_k; k_offset++) {
                WeightVector fetched_weights[A_W];
                bool bank_busy[A_W] = {false};
                int fetched_rf_idx[A_W] = {0};
                bool is_negative[A_W] = {false};
                
                for (int i = 0; i < A_W; i++) {
                    load_WeightVector_SRAM_to_array(
                        i, i, k_offset, k_start, mem, fetched_weights, bank_busy, 
                        fetched_rf_idx, is_negative, sign_map, in_pos_start_block);
                }

                char spike_mask[A_W][A_D] = {0};
                for (int i = 0; i < A_W; i++) {
                    for (int t = 0; t < A_D; t++) {
                        spike_mask[i][t] = local_spike_data[fetched_rf_idx[i] % max_ic_per_spike_rf][t];
                    }
                }

                cycle_count++;
                arr3d.compute_WA_one_cycle(fetched_weights, bank_busy, spike_mask, is_negative);
            }
            return;
        }

        // Từ đây trở xuống là có NZ (ena_nz = true) 
        // if (global_bitmap == 0) {
        //     non_zero_skip_count++;
        //     return;
        // }

        unsigned char bank_bitmaps[A_W] = {0};
        split_global_to_local_bitmaps(global_bitmap, bank_bitmaps);

        while (true) {
            unsigned char all_empty = 0;
            for (int i = 0; i < A_W; i++) all_empty |= bank_bitmaps[i];
            if (!all_empty) break;

            WeightVector fetched_weights[A_W];
            bool bank_busy[A_W] = {false};
            int fetched_rf_idx[A_W] = {0};
            bool is_negative[A_W] = {false};

            // Mỗi bank tự lấy việc của mình
            for (int i = 0; i < A_W; i++) {
                int k_offset = address_generator(bank_bitmaps[i]);
                if (k_offset != -1) {
                    load_WeightVector_SRAM_to_array(
                        i, i, k_offset, k_start, mem, fetched_weights, bank_busy, 
                        fetched_rf_idx, is_negative, sign_map, in_pos_start_block);
                }
            }

            // Nếu bật LB, cho phép vay mượn
            if (ena_lb) {
                load_balancer(bank_bitmaps, k_start, mem, fetched_weights, bank_busy, fetched_rf_idx, is_negative, sign_map, in_pos_start_block);
            }

            char spike_mask[A_W][A_D] = {0};
            for (int i = 0; i < A_W; i++) {
                if (bank_busy[i]) {
                    for (int t = 0; t < A_D; t++) {
                        spike_mask[i][t] = local_spike_data[fetched_rf_idx[i] % max_ic_per_spike_rf][t];
                    }
                }
            }

            cycle_count++;
            arr3d.compute_WA_one_cycle(fetched_weights, bank_busy, spike_mask, is_negative);
        }
    }

    int get_cycle_count() { return cycle_count; }
    long long get_non_zero_skip_count() { return non_zero_skip_count; }
    long long get_sram_reads() { return weight_load_SRAM_to_array_count; }
};

// =========================================================================
// Khối Quản lý & Tái sử dụng Spike Memory (Mô phỏng Router)
// =========================================================================
class AsyncCoreMemRouter {
private:
    long long spike_mem_reads = 0;
public:
    void load_spikes_to_core(
        int core_id, int in_pos_start, int K, int C_in_real, int input_width,
        const vector<char>& input_spikes, SpikeRF& spike_rf)
    {
        spike_rf.in_pos_start = in_pos_start;
        spike_rf.reset_spike_rf();
        
        for (int k = 0; k < K; k++) {
            int in_pos = in_pos_start + k;
            if (in_pos >= 0 && in_pos < input_width) {
                for (int c = 0; c < C_in_real; c++) {
                    for (int t = 0; t < A_D; t++) {
                        spike_rf.local_spike[k * 8 + c][t] = input_spikes[(c * input_width + in_pos) * A_D + t];
                    }
                }
            }
        }
    }

    void add_mem_reads(long long reads) { spike_mem_reads += reads; }
    long long get_spike_mem_reads() { return spike_mem_reads; }
};

// =========================================================================
// Khối Tích Hợp Accelerator (Cụm 9 Cores độc lập)
// =========================================================================
class SNN_Hardware_Accelerator {
public:
    SpikeRF spike_rf[NUM_CORES];
    MultiBankMemory core_mems[NUM_CORES];
    ComputationArray3D core_array3d[NUM_CORES];
    NonZeroDataFetcher core_fetchers[NUM_CORES];
    AsyncCoreMemRouter mem_router;

    void SConv_OutputStationary_Sim(
        const vector<char>& input_spikes,
        const vector<int8_t>& sign_map, 
        const param& p,
        int32_t* output_conv,
        int16_t* output_multispike,
        bool is_layer_1,
        bool ena_nz = true,
        bool ena_lb = true)
    {
        int K = p.kernel_size;
        int Cin_param = p.channel_in;
        int Cout = p.channel_out;
        int Cin_real = is_layer_1 ? 3 : Cin_param; // Giá trị 3 đang fix cứng cho input model biết sẵn, chưa phải trường hợp tổng quát. Nếu muốn tổng quát, cần truyền thêm tham số C_in_real từ bên ngoài.

        // 1. Setup SRAM weights for all 9 cores independently
        for (int i = 0; i < NUM_CORES; i++) {
            core_mems[i].load_weight_DRAM_to_SRAM(0, K, Cin_real, Cin_param, Cout, p.weight);
        }

        // 2. Process Output Batch
        for (int out_batch_start = 0; out_batch_start < p.output_width; out_batch_start += NUM_CORES) {
            
            int batch_in_start = out_batch_start - p.padding;
            int batch_in_end = out_batch_start + NUM_CORES - 1 + K - 1 - p.padding;
            int valid_spatial = 0;
            for(int i = batch_in_start; i <= batch_in_end; i++){
                if(i >= 0 && i < p.input_width) valid_spatial++;
            }
            mem_router.add_mem_reads(valid_spatial * Cin_real * A_D);

            // Cores run asynchronously
            for (int core = 0; core < NUM_CORES; core++) {
                int out_pos = out_batch_start + core;
                if (out_pos >= p.output_width) continue;

                int in_pos_start = out_pos - p.padding;
                mem_router.load_spikes_to_core(core, in_pos_start, K, Cin_real, p.input_width, input_spikes, spike_rf[core]);
                core_array3d[core].reset_v_reg();

                int num_k_blocks = (K + 7) / 8;
                for (int k_block = 0; k_block < num_k_blocks; k_block++) {
                    int k_start = k_block * 8;
                    int valid_k = min(8, K - k_start);
                    
                    unsigned long long global_bitmap = core_fetchers[core].generate_64_global_bitmap(
                        spike_rf[core].local_spike, k_start, valid_k, Cin_real);

                    core_fetchers[core].fetch_data_and_compute(
                        global_bitmap, k_start, valid_k, core_mems[core], spike_rf[core].local_spike, 
                        core_array3d[core], sign_map, in_pos_start + k_start, ena_nz, ena_lb);
                }

                // 3. Rate Coding Thresholding & Mask (Multispike Logic)
                for (int oc = 0; oc < Cout; oc++) {
                    int val = core_array3d[core].get_v_reg(oc);
                    output_conv[oc * p.output_width + out_pos] = val; // Lưu kết quả sau conv (AC ops)

                    int out_val = 0;
                    int t0 = p.threshold[oc * 4 + 0];
                    int t1 = p.threshold[oc * 4 + 1];
                    int t2 = p.threshold[oc * 4 + 2];
                    int t3 = p.threshold[oc * 4 + 3];
                    int mask = p.mask[oc];

                    if (mask == 0) {
                        if      (val >= t3) out_val = 4;
                        else if (val >= t2) out_val = 3;
                        else if (val >= t1) out_val = 2;
                        else if (val >= t0) out_val = 1;
                        else                out_val = 0;
                    } else {
                        if      (val <= t3) out_val = 4;
                        else if (val <= t2) out_val = 3;
                        else if (val <= t1) out_val = 2;
                        else if (val <= t0) out_val = 1;
                        else                out_val = 0;
                    }
                    output_multispike[oc * p.output_width + out_pos] = out_val; // Lưu kết quả sau multispike
                }
            }
        }
    }
    
    void get_metrics(long long& SOP, long long& skips, long long& cycles, long long& sram_reads, long long& mem_reads) {
        SOP = 0; skips = 0; cycles = 0; sram_reads = 0; mem_reads = mem_router.get_spike_mem_reads();
        for (int i = 0; i < NUM_CORES; i++) {
            SOP += core_array3d[i].get_SOP_count();
            skips += core_fetchers[i].get_non_zero_skip_count();
            cycles += core_fetchers[i].get_cycle_count();
            sram_reads += core_fetchers[i].get_sram_reads();
        }
    }
};
