#include <iostream>
#include <vector>
#include <fstream>
#include <string>
#include <direct.h> // For _mkdir
#include "SNN_Hardware_V3.h"

using namespace std;

// Global CSV file for metrics
ofstream metrics_csv;

// =========================================================================
// Các hàm tiện ích in ấn, lưu file và so sánh
// =========================================================================

void conv1d_golden(const int16_t* input, const param& p, int16_t* output) {
    for (int i = 0; i < p.channel_out; i++) {
        for (int j = 0; j < p.output_width; j++) {
            int sum = 0;
            for (int c = 0; c < p.channel_in; c++) {
                for (int k = 0; k < p.kernel_size; k++) {
                    int in_w = j + k - p.padding; 
                    if (in_w < 0 || in_w >= p.input_width) continue; 
                    int input_idx = c * p.input_width + in_w;
                    int weight_idx = i * (p.channel_in * p.kernel_size) + c * p.kernel_size + k;
                    sum += input[input_idx] * p.weight[weight_idx];
                }
            }
            output[i * p.output_width + j] = sum;
        }
    }
}

void conv1d_final_golden(const int16_t* input, const param_final_layer& p, int16_t* output) {
    for (int i = 0; i < p.channel_out; i++) {
        for (int j = 0; j < p.output_width; j++) {
            int sum = 0;
            for (int c = 0; c < p.channel_in; c++) {
                for (int k = 0; k < p.kernel_size; k++) {
                    int in_w = j + k - p.padding; 
                    if (in_w < 0 || in_w >= p.input_width) continue; 
                    int input_idx = c * p.input_width + in_w;
                    int weight_idx = i * (p.channel_in * p.kernel_size) + c * p.kernel_size + k;
                    sum += input[input_idx] * p.weight[weight_idx];
                }
            }
            output[i * p.output_width + j] = sum;
        }
    }
}

void multispike_golden(int16_t* input, const param& p) {
    for(int i = 0; i < p.channel_out; i++) {
        int8_t current_mask = p.mask[i];
        int t0 = p.threshold[i * 4 + 0];
        int t1 = p.threshold[i * 4 + 1];
        int t2 = p.threshold[i * 4 + 2];
        int t3 = p.threshold[i * 4 + 3];

        for(int j = 0; j < p.output_width; j++) {
            int idx = i * p.output_width + j;
            int in_val = input[idx];
            int out_val = 0;
            if(current_mask == 0) { 
                if      (in_val >= t3) out_val = 4;
                else if (in_val >= t2) out_val = 3;
                else if (in_val >= t1) out_val = 2;
                else if (in_val >= t0) out_val = 1;
                else                   out_val = 0;
            } 
            else {
                if      (in_val <= t3) out_val = 4;
                else if (in_val <= t2) out_val = 3;
                else if (in_val <= t1) out_val = 2;
                else if (in_val <= t0) out_val = 1;
                else                   out_val = 0;
            }
            input[idx] = out_val;
        }       
    }
}

// void encode_input_sensor(const int16_t* sensor, int width, vector<char>& spikes, vector<int8_t>& sign_map) {
//     // 1. Tìm giá trị tuyệt đối lớn nhất trong mảng sensor
//     int16_t max_abs_val = 0;
//     for (int i = 0; i < width; ++i) {
//         int16_t current_abs = std::abs(sensor[i]);
//         if (current_abs > max_abs_val) {
//             max_abs_val = current_abs;
//         }
//     }

//     // 2. Tính hệ số n = ceil(max_abs_val / A_D)
//     int n = 1;
//     if (max_abs_val > 0) {
//         n = static_cast<int>(std::ceil(static_cast<float>(max_abs_val) / A_D));
//     }

//     // 3. Cấp phát bộ nhớ dựa trên n được tính toán động
//     spikes.assign(n * width * A_D, 0);
//     sign_map.assign(width, 0);
    
//     // 4. Sinh Spike tổng quát cho n kênh
//     for (int i = 0; i < width; i++) {
//         // Lưu dấu
//         if (sensor[i] < 0) sign_map[i] = 1;
        
//         int mag = std::abs(sensor[i]);
        
//         // Duyệt qua từng kênh chunk (từ kênh 0 đến kênh n-1)
//         for (int k = 0; k < n; k++) {
//             // Tính số lượng xung (spike) rơi vào kênh k hiện tại
//             // Tương đương với: min(max(mag - 0, 0), 8), min(max(mag - 8, 0), 8), ...
//             int spikes_in_chunk = std::min(std::max(mag - k * A_D, 0), A_D);
            
//             // Đổ các bit 1 vào mảng spikes
//             for(int t = 0; t < spikes_in_chunk; t++) {
//                 spikes[(k * width + i) * A_D + t] = 1;
//             }
//         }
//     }
// }
void encode_input_sensor(const int16_t* sensor, int width, vector<char>& spikes, vector<int8_t>& sign_map) {
    // 1. Tìm giá trị tuyệt đối lớn nhất trong mảng sensor
    int16_t max_abs_val = 0;
    for (int i = 0; i < width; ++i) {
        int16_t current_abs = std::abs(sensor[i]);
        if (current_abs > max_abs_val) {
            max_abs_val = current_abs;
        }
    }

    // 2. Tính hệ số n = ceil(max_abs_val / A_D)
    int n = 1;
    if (max_abs_val > 0) {
        n = static_cast<int>(std::ceil(static_cast<float>(max_abs_val) / A_D));
    }

    // 3. Cấp phát bộ nhớ
    spikes.assign(n * width * A_D, 0);
    sign_map.assign(width, 0);
    
    // [BƯỚC THÊM]: Mảng tạm để lưu giá trị nguyên trước khi băm bit
    vector<int8_t> expanded_vals(n * width, 0);
    
    // 4. Sinh Spike tổng quát cho n kênh
    for (int i = 0; i < width; i++) {
        if (sensor[i] < 0) sign_map[i] = 1;
        
        int mag = std::abs(sensor[i]);
        
        for (int k = 0; k < n; k++) {
            // Giá trị phân mảnh nguyên (Ví dụ: 21 -> 8, 8, 5)
            int spikes_in_chunk = std::min(std::max(mag - k * A_D, 0), A_D);
            
            // "Chụp" lại giá trị này vào mảng tạm
            expanded_vals[k * width + i] = spikes_in_chunk;
            
            // Đổ các bit 1 vào mảng spikes cho phần cứng
            for(int t = 0; t < spikes_in_chunk; t++) {
                spikes[(k * width + i) * A_D + t] = 1;
            }
        }
    }

    // 5. Ghi mảng giá trị nguyên ra file txt để kiểm tra
    string debug_file = "E:\\HUST20252\\Project I\\Autoencoder\\FINAL_PROJECT_I_EDABK\\Output model SNN\\expanded_input_debug.txt";
    ofstream file(debug_file);
    if(file.is_open()){
        // Ghi mỗi kênh thành 1 hàng
        for (int k = 0; k < n; k++) {
            for (int i = 0; i < width; i++) {
                file << (int)expanded_vals[k * width + i] << " ";
            }
            file << "\n";
        }
        file.close();
        cout << "[DEBUG] Da luu mang gia tri mo rong (Truoc khi bam bit) vao:\n        " << debug_file << "\n";
    } else {
        cout << "[LOI] Khong the tao file debug: " << debug_file << "\n";
    }
}

void encode_multispike_output(const int16_t* data, int cout, int width, vector<char>& spikes) {
    spikes.assign(cout * width * A_D, 0);
    for (int c = 0; c < cout; c++) {
        for (int i = 0; i < width; i++) {
            int v = data[c * width + i];
            for (int t = 0; t < v; t++) {
                spikes[(c * width + i) * A_D + t] = 1;
            }
        }
    }
}

template <typename T>
bool compare_arrays(const T* golden, const T* hw, int size, const string& name) {
    int mismatch = 0;
    for(int i = 0; i < size; i++) {
        if(golden[i] != hw[i]) {
            mismatch++;
            if (mismatch <= 5) {
                cout << "Mismatch at index " << i << ": Golden=" << golden[i] << " HW=" << hw[i] << "\n";
            }
        }
    }
    if (mismatch == 0) {
        cout << "[PASS] " << name << " -> 100% BIT-ACCURATE MATCH!\n";
        return true;
    } else {
        cout << "[FAIL] " << name << " -> " << mismatch << " mismatches out of " << size << "!\n";
        return false;
    }
}

template <typename T>
void save_to_file(const string& filepath, const T* array, int rows, int cols) {
    ofstream file(filepath);
    if (!file.is_open()) {
        cout << "Could not open file " << filepath << " for writing.\n";
        return;
    }
    for (int i = 0; i < rows; i++) {
        for (int j = 0; j < cols; j++) {
            file << array[i * cols + j] << " ";
        }
        file << "\n";
    }
    file.close();
}

// =========================================================================
// Hàm chạy và kiểm tra 1 Layer
// =========================================================================

void test_layer(const param& p, int16_t* input_data, int16_t* next_layer_input, bool is_layer_1, int layer_num, bool ena_nz = true, bool ena_lb = true) {
    if (ena_nz && ena_lb) {
        cout << "--------------------------------------------------------\n";
        cout << "Running Layer " << layer_num << " (Cin=" << (int)p.channel_in << ", Cout=" << (int)p.channel_out << ", K=" << p.kernel_size << ")\n";
    }
    
    // --- GOLDEN SOFTWARE MODEL ---
    int16_t golden_conv_out[8 * 500] = {0}; 
    int16_t golden_multi_out[8 * 500] = {0}; 

    conv1d_golden(input_data, p, golden_conv_out);
    
    for(int i = 0; i < p.channel_out * p.output_width; i++) {
        golden_multi_out[i] = golden_conv_out[i];
    }
    multispike_golden(golden_multi_out, p);
    
    for(int i = 0; i < p.channel_out * p.output_width; i++) {
        next_layer_input[i] = golden_multi_out[i];
    }

    // --- MÃ HÓA SPIKE ĐẦU VÀO CHO HARDWARE ---
    vector<char> hw_input_spikes;
    vector<int8_t> hw_sign_map;
    
    if (is_layer_1) {
        encode_input_sensor(input_data, p.input_width, hw_input_spikes, hw_sign_map);
    } else {
        encode_multispike_output(input_data, p.channel_in, p.input_width, hw_input_spikes);
    }

    int32_t hw_conv_out[8 * 500] = {0};
    int16_t hw_multi_out[8 * 500] = {0};
    
    // --- MÔ PHỎNG PHẦN CỨNG (SNN_Hardware_V3) ---
    SNN_Hardware_Accelerator hw;
    hw.SConv_OutputStationary_Sim(hw_input_spikes, hw_sign_map, p, hw_conv_out, hw_multi_out, is_layer_1, ena_nz, ena_lb);

    if (ena_nz && ena_lb) {
        // Chỉ lưu kết quả ở lần chạy cấu hình đầy đủ
        string dir = "E:\\HUST20252\\Project I\\Autoencoder\\Output model SNN\\";
        save_to_file(dir + "output_1_layer" + to_string(layer_num) + ".txt", hw_conv_out, p.channel_out, p.output_width);
        save_to_file(dir + "output_2_layer" + to_string(layer_num) + ".txt", hw_multi_out, p.channel_out, p.output_width);
    }

    // --- SO SÁNH & IN KẾT QUẢ ---
    // So sánh đầu ra Conv (với mảng hw_conv_out là int32_t, ta cần cast để so sánh với int16_t golden)
    int16_t hw_conv_out_16[8 * 500] = {0};
    for(int i=0; i < p.channel_out * p.output_width; i++) hw_conv_out_16[i] = hw_conv_out[i];

    if (ena_nz && ena_lb) {
        compare_arrays(golden_conv_out, hw_conv_out_16, p.channel_out * p.output_width, "Layer " + to_string(layer_num) + " Output Conv");
        compare_arrays(golden_multi_out, hw_multi_out, p.channel_out * p.output_width, "Layer " + to_string(layer_num) + " Output Multispike");
    }
    
    long long SOP_count, non_zero_skip_count, cycle_count, sram_reads, mem_reads;
    hw.get_metrics(SOP_count, non_zero_skip_count, cycle_count, sram_reads, mem_reads);

    string mode = (!ena_nz) ? "No NZ, No LB" : (ena_lb ? "NZ + LB" : "NZ only");
    cout << "  [" << mode << "] Cycles: " << cycle_count 
         << " | Skips: " << non_zero_skip_count 
         << " | SOPs: " << SOP_count << "\n";

    if (metrics_csv.is_open()) {
        metrics_csv << "Layer " << layer_num << ","
                    << mode << ","
                    << cycle_count << ","
                    << non_zero_skip_count << ","
                    << SOP_count << ","
                    << sram_reads << ","
                    << mem_reads << "\n";
    }
}

void test_final_layer(const param_final_layer& p, int16_t* input_data, int layer_num, bool ena_nz = true, bool ena_lb = true) {
    if (ena_nz && ena_lb) {
        cout << "--------------------------------------------------------\n";
        cout << "Running Final Layer " << layer_num << " (Cin=" << (int)p.channel_in << ", Cout=" << (int)p.channel_out << ", K=" << p.kernel_size << ")\n";
    }
    
    // --- GOLDEN SOFTWARE MODEL ---
    int16_t golden_conv_out[8 * 500] = {0}; 
    conv1d_final_golden(input_data, p, golden_conv_out);

    // --- MÃ HÓA SPIKE ĐẦU VÀO CHO HARDWARE ---
    vector<char> hw_input_spikes;
    vector<int8_t> hw_sign_map;
    encode_multispike_output(input_data, p.channel_in, p.input_width, hw_input_spikes);

    int32_t hw_conv_out[8 * 500] = {0};
    int16_t hw_multi_out[8 * 500] = {0}; // Không dùng đến nhưng vẫn khai báo để khớp API
    
    // --- MÔ PHỎNG PHẦN CỨNG (SNN_Hardware_V3) ---
    // Để tái sử dụng hàm SConv_OutputStationary_Sim, ta tạo một param giả lập thiếu threshold/mask
    param p_dummy;
    p_dummy.channel_in = p.channel_in;
    p_dummy.channel_out = p.channel_out;
    p_dummy.kernel_size = p.kernel_size;
    p_dummy.input_deep = p.input_deep;
    p_dummy.input_width = p.input_width;
    p_dummy.output_width = p.output_width;
    p_dummy.padding = p.padding;
    p_dummy.weight = p.weight;
    
    int16_t dummy_threshold[8 * 4] = {0};
    int8_t dummy_mask[8] = {0};
    p_dummy.threshold = dummy_threshold;
    p_dummy.mask = dummy_mask;

    SNN_Hardware_Accelerator hw;
    hw.SConv_OutputStationary_Sim(hw_input_spikes, hw_sign_map, p_dummy, hw_conv_out, hw_multi_out, false, ena_nz, ena_lb);

    if (ena_nz && ena_lb) {
        // Lưu kết quả ra file
        string dir = "E:\\HUST20252\\Project I\\Autoencoder\\Output model SNN\\";
        save_to_file(dir + "output_1_layer" + to_string(layer_num) + ".txt", hw_conv_out, p.channel_out, p.output_width);
        // Lưu output_2 y hệt output_1 do không có multispike
        save_to_file(dir + "output_2_layer" + to_string(layer_num) + ".txt", hw_conv_out, p.channel_out, p.output_width);
    }

    // --- SO SÁNH & IN KẾT QUẢ ---
    int16_t hw_conv_out_16[8 * 500] = {0};
    for(int i=0; i < p.channel_out * p.output_width; i++) hw_conv_out_16[i] = hw_conv_out[i];

    if (ena_nz && ena_lb) {
        compare_arrays(golden_conv_out, hw_conv_out_16, p.channel_out * p.output_width, "Layer " + to_string(layer_num) + " Output Conv");
    }
    
    long long SOP_count, non_zero_skip_count, cycle_count, sram_reads, mem_reads;
    hw.get_metrics(SOP_count, non_zero_skip_count, cycle_count, sram_reads, mem_reads);

    string mode = (!ena_nz) ? "No NZ, No LB" : (ena_lb ? "NZ + LB" : "NZ only");
    cout << "  [" << mode << "] Cycles: " << cycle_count 
         << " | Skips: " << non_zero_skip_count 
         << " | SOPs: " << SOP_count << "\n";

    if (metrics_csv.is_open()) {
        metrics_csv << "Layer " << layer_num << " (Final),"
                    << mode << ","
                    << cycle_count << ","
                    << non_zero_skip_count << ","
                    << SOP_count << ","
                    << sram_reads << ","
                    << mem_reads << "\n";
    }
}

int main() {
    // Tạo thư mục nếu chưa tồn tại
    _mkdir("E:\\HUST20252\\Project I\\Autoencoder\\Output model SNN");

    // Mở file CSV
    metrics_csv.open("E:\\HUST20252\\Project I\\Autoencoder\\Output model SNN\\metrics_comparison.csv");
    if (metrics_csv.is_open()) {
        metrics_csv << "Layer,Scenario,Cycles,Skips,SOP_Count,SRAM_Reads,Spike_Mem_Reads\n";
    }

    int16_t mem_1[2800] = {0};
    int16_t mem_2[2800] = {0};

    for(int i = 0; i < 500; i++) mem_1[i] = input_sensor[i];

    // Chạy 3 scenario cho mỗi layer
    auto run_layer = [&](auto func, auto p, int16_t* in, int16_t* out, bool is_L1, int L) {
        func(p, in, out, is_L1, L, true, true);   // 3. NZ + LB
        func(p, in, out, is_L1, L, true, false);  // 2. NZ only
        func(p, in, out, is_L1, L, false, false); // 1. Dense (No NZ)
    };
    
    run_layer(test_layer, layer1_param, mem_1, mem_2, true, 1);
    run_layer(test_layer, layer2_param, mem_2, mem_1, false, 2);
    run_layer(test_layer, layer3_param, mem_1, mem_2, false, 3);
    run_layer(test_layer, layer4_param, mem_2, mem_1, false, 4);
    run_layer(test_layer, layer5_param, mem_1, mem_2, false, 5);
    run_layer(test_layer, layer6_param, mem_2, mem_1, false, 6);
    run_layer(test_layer, layer7_param, mem_1, mem_2, false, 7);
    
    // Layer 8 (Test_final_layer signature has 1 less arg, so call manually)
    test_final_layer(layer8_param, mem_2, 8, true, true);
    test_final_layer(layer8_param, mem_2, 8, true, false);
    test_final_layer(layer8_param, mem_2, 8, false, false);
    
    if (metrics_csv.is_open()) metrics_csv.close();

    cout << "--------------------------------------------------------\n";
    cout << "Simulation completed successfully. Output files saved to Output model SNN folder.\n";
    cout << "Metrics exported to metrics_comparison.csv\n";

    return 0;
}
