import os

def read_values_from_file(filepath):
    """Đọc toàn bộ giá trị số nguyên từ file txt."""
    with open(filepath, 'r') as f:
        content = f.read()
    # Tách các giá trị bằng khoảng trắng hoặc dấu xuống dòng
    return [int(x) for x in content.split() if x.strip()]

def compare_folders(golden_dir, snn_dir, num_layers=8):
    print("="*60)
    print(f"BẮT ĐẦU SO SÁNH OUTPUT: SNN vs C++ Golden Model")
    print("="*60)
    
    all_matched = True
    
    for layer in range(1, num_layers + 1):
        print(f"\n--- Layer {layer} ---")
        
        # Có 2 loại output: output_1 (Conv) và output_2 (Multispike)
        for out_type in [1, 2]:
            filename = f"output_{out_type}_layer{layer}.txt"
            
            golden_path = os.path.join(golden_dir, filename)
            snn_path = os.path.join(snn_dir, filename)
            
            if not os.path.exists(golden_path) or not os.path.exists(snn_path):
                print(f"[!] Bỏ qua {filename} (Không tìm thấy file ở một trong hai thư mục)")
                continue
                
            golden_vals = read_values_from_file(golden_path)
            snn_vals = read_values_from_file(snn_path)
            
            if len(golden_vals) != len(snn_vals):
                print(f"[FAIL] {filename}: Lệch số lượng phần tử! (Golden: {len(golden_vals)} vs SNN: {len(snn_vals)})")
                all_matched = False
                continue
                
            mismatches = 0
            for idx, (g, s) in enumerate(zip(golden_vals, snn_vals)):
                if g != s:
                    if mismatches < 5:  # Chỉ in 5 lỗi đầu tiên để tránh trôi màn hình
                        print(f"       -> Mismatch tại index {idx}: Golden = {g}, SNN = {s}")
                    mismatches += 1
            
            if mismatches == 0:
                print(f"[PASS] {filename}: 100% KHỚP NHAU ({len(golden_vals)} phần tử)")
            else:
                print(f"[FAIL] {filename}: Có {mismatches} điểm sai lệch / Tổng {len(golden_vals)} phần tử!")
                all_matched = False

    print("\n" + "="*60)
    if all_matched:
        print("🎉 TỔNG KẾT: XUẤT SẮC! Toàn bộ output của SNN khớp 100% với Golden Model!")
    else:
        print("⚠️ TỔNG KẾT: Có sự sai lệch giữa hai mô hình. Vui lòng kiểm tra lại log ở trên.")
    print("="*60)

if __name__ == "__main__":
    # Đường dẫn tương đối từ thư mục Final_Project_I_EDABK ra các thư mục Output
    golden_dir = r"E:\\HUST20252\\Project I\\Autoencoder\\Final_Project_I_EDABK\\Output model"
    snn_dir = r"E:\\HUST20252\\Project I\\Autoencoder\\Final_Project_I_EDABK\\Output model SNN"

    compare_folders(golden_dir, snn_dir, num_layers=8)
