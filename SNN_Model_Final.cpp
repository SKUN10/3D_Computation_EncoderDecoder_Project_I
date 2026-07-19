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
// Hàm tiện ích lưu file
// =========================================================================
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
// Các hàm mã hóa Spike
// =========================================================================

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

    // 3. Cấp phát bộ nhớ dựa trên n được tính toán động
    spikes.assign(n * width * A_D, 0);
    sign_map.assign(width, 0);
    
    // 4. Sinh Spike tổng quát cho n kênh
    for (int i = 0; i < width; i++) {
        // Lưu dấu
        if (sensor[i] < 0) sign_map[i] = 1;
        
        int mag = std::abs(sensor[i]);
        
        // Duyệt qua từng kênh chunk (từ kênh 0 đến kênh n-1)
        for (int k = 0; k < n; k++) {
            // Tính số lượng xung (spike) rơi vào kênh k hiện tại
            // Tương đương với: min(max(mag - 0, 0), 8), min(max(mag - 8, 0), 8), ...
            int spikes_in_chunk = std::min(std::max(mag - k * A_D, 0), A_D);

            /* ví dụ mag = 15 
            k = 0: min(max(15 - 0, 0), 8) = min(15, 8) = 8
                k = 1: min(max(15 - 8, 0), 8) = min(7, 8) = 7
            */
            
            // Đổ các bit 1 vào mảng spikes
            for(int t = 0; t < spikes_in_chunk; t++) {
                spikes[(k * width + i) * A_D + t] = 1;
            }
        }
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

// =========================================================================
// Hàm thu thập số đo cho 1 Layer
// =========================================================================

void extract_metrics_layer(const param& p, int16_t* input_data, int16_t* next_layer_input, bool is_layer_1, int layer_num, bool ena_nz = true, bool ena_lb = true) {
    if (ena_nz && ena_lb) {
        cout << "Extracting Metrics: Layer " << layer_num << " (Cin=" << (int)p.channel_in << ", Cout=" << (int)p.channel_out << ", K=" << p.kernel_size << ")\n";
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
    
    // --- MÔ PHỎNG PHẦN CỨNG ---
    SNN_Hardware_Accelerator hw;
    hw.SConv_OutputStationary_Sim(hw_input_spikes, hw_sign_map, p, hw_conv_out, hw_multi_out, is_layer_1, ena_nz, ena_lb);

    // Mặc định lưu next_layer_input ở cấu hình đầy đủ nhất để chạy tiếp Layer sau
    if (ena_nz && ena_lb) {
        for(int i = 0; i < p.channel_out * p.output_width; i++) {
            next_layer_input[i] = hw_multi_out[i];
        }
        
        // LƯU KẾT QUẢ RA FILE (Chỉ lưu ở cấu hình NZ + LB)
        string dir = "E:\\HUST20252\\Project I\\Autoencoder\\FINAL_PROJECT_I_EDABK\\Output model SNN\\";
        save_to_file(dir + "output_1_layer" + to_string(layer_num) + ".txt", hw_conv_out, p.channel_out, p.output_width);
        save_to_file(dir + "output_2_layer" + to_string(layer_num) + ".txt", hw_multi_out, p.channel_out, p.output_width);
    }

    // --- TRÍCH XUẤT SỐ ĐO (METRICS) ---
    long long SOP_count, non_zero_skip_count, cycle_count, sram_reads, mem_reads;
    hw.get_metrics(SOP_count, non_zero_skip_count, cycle_count, sram_reads, mem_reads);

    string mode = (!ena_nz) ? "No NZ No LB" : (ena_lb ? "NZ + LB" : "NZ only");
    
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

void extract_metrics_final_layer(const param_final_layer& p, int16_t* input_data, int layer_num, bool ena_nz = true, bool ena_lb = true) {
    if (ena_nz && ena_lb) {
        cout << "Extracting Metrics: Final Layer " << layer_num << " (Cin=" << (int)p.channel_in << ", Cout=" << (int)p.channel_out << ", K=" << p.kernel_size << ")\n";
    }

    // --- MÃ HÓA SPIKE ĐẦU VÀO CHO HARDWARE ---
    vector<char> hw_input_spikes;
    vector<int8_t> hw_sign_map;
    encode_multispike_output(input_data, p.channel_in, p.input_width, hw_input_spikes);

    int32_t hw_conv_out[8 * 500] = {0};
    int16_t hw_multi_out[8 * 500] = {0};
    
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
        // LƯU KẾT QUẢ RA FILE CHO FINAL LAYER
        string dir = "E:\\HUST20252\\Project I\\Autoencoder\\FINAL_PROJECT_I_EDABK\\Output model SNN\\";
        save_to_file(dir + "output_1_layer" + to_string(layer_num) + ".txt", hw_conv_out, p.channel_out, p.output_width);
        save_to_file(dir + "output_2_layer" + to_string(layer_num) + ".txt", hw_conv_out, p.channel_out, p.output_width); // final layer output 2 giống output 1
    }

    long long SOP_count, non_zero_skip_count, cycle_count, sram_reads, mem_reads;
    hw.get_metrics(SOP_count, non_zero_skip_count, cycle_count, sram_reads, mem_reads);

    string mode = (!ena_nz) ? "No NZ No LB" : (ena_lb ? "NZ + LB" : "NZ only");
    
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
    _mkdir("E:\\HUST20252\\Project I\\Autoencoder\\FINAL_PROJECT_I_EDABK\\Output model SNN");

    // Mở file CSV
    metrics_csv.open("E:\\HUST20252\\Project I\\Autoencoder\\FINAL_PROJECT_I_EDABK\\Output model SNN\\metrics_comparison.csv");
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
    
    run_layer(extract_metrics_layer, layer1_param, mem_1, mem_2, true, 1);
    run_layer(extract_metrics_layer, layer2_param, mem_2, mem_1, false, 2);
    run_layer(extract_metrics_layer, layer3_param, mem_1, mem_2, false, 3);
    run_layer(extract_metrics_layer, layer4_param, mem_2, mem_1, false, 4);
    run_layer(extract_metrics_layer, layer5_param, mem_1, mem_2, false, 5);
    run_layer(extract_metrics_layer, layer6_param, mem_2, mem_1, false, 6);
    run_layer(extract_metrics_layer, layer7_param, mem_1, mem_2, false, 7);
    
    // Layer 8 (Test_final_layer signature has 1 less arg, so call manually)
    extract_metrics_final_layer(layer8_param, mem_2, 8, true, true);
    extract_metrics_final_layer(layer8_param, mem_2, 8, true, false);
    extract_metrics_final_layer(layer8_param, mem_2, 8, false, false);
    
    if (metrics_csv.is_open()) metrics_csv.close();

    cout << "--------------------------------------------------------\n";
    cout << "Metrics successfully extracted and output texts saved to: Output model SNN folder\n";

    return 0;
}