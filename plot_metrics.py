import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

def main():
    # Thư mục Output model SNN nằm cùng cấp với Final_Project_I_EDABK
    csv_file = r'E:\\HUST20252\\Project I\\Autoencoder\\Final_Project_I_EDABK\\Output model SNN\\metrics_comparison.csv'
    
    if not os.path.exists(csv_file):
        print(f"Error: {csv_file} not found!")
        return

    # 1. Đọc dữ liệu từ CSV
    df = pd.read_csv(csv_file)

    # Danh sách các metrics cần vẽ
    metrics = ['Cycles', 'SOP_Count', 'SRAM_Reads', 'Spike_Mem_Reads']
    
    # Tiêu đề biểu đồ tương ứng
    titles = {
        'Cycles': 'Số Chu Kỳ Máy (Hardware Cycles)',
        'SOP_Count': 'Số phép tính Synaptic (SOP Count)',
        'SRAM_Reads': 'Số lần đọc Trọng số từ SRAM',
        'Spike_Mem_Reads': 'Số lần đọc Spike từ bộ nhớ'
    }

    # Định dạng lại thứ tự các hàng (Layer)
    layer_order = ['Layer 1', 'Layer 2', 'Layer 3', 'Layer 4', 'Layer 5', 'Layer 6', 'Layer 7', 'Layer 8 (Final)']
    cols = ['No NZ No LB', 'NZ only', 'NZ + LB']
    colors = ['#FF9999', '#66B2FF', '#99FF99']

    # Tạo thư mục Plot_metrics nếu chưa tồn tại
    plot_dir = 'Plot_metrics'
    os.makedirs(plot_dir, exist_ok=True)

    for metric in metrics:
        # Khởi tạo Figure riêng cho từng metric
        fig, ax = plt.subplots(figsize=(12, 6))
        
        # Reshape data cho metric hiện tại
        pivot_df = df.pivot(index='Layer', columns='Scenario', values=metric)
        pivot_df = pivot_df.reindex(columns=cols)
        pivot_df = pivot_df.reindex(layer_order)

        # Vẽ biểu đồ
        pivot_df.plot(kind='bar', ax=ax, color=colors, width=0.8, edgecolor='black', linewidth=1)

        ax.set_title(titles[metric], fontsize=16, fontweight='bold', pad=15)
        ax.set_xlabel('Các Lớp (Layers)', fontsize=14)
        ax.set_ylabel(metric, fontsize=14)
        
        ax.tick_params(axis='x', rotation=0, labelsize=11)
        ax.tick_params(axis='y', labelsize=11)
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        ax.legend(title='Cấu hình Kiến trúc', fontsize='11', title_fontsize='12')

        # In giá trị lên cột
        for p in ax.patches:
            height = p.get_height()
            if not np.isnan(height) and height > 0:
                ax.annotate(f'{int(height):,}',
                            (p.get_x() + p.get_width() / 2., height),
                            ha='center', va='bottom',
                            fontsize=10, color='black', xytext=(0, 3),
                            textcoords='offset points', rotation=90)

        # Tối ưu khoảng trắng
        plt.tight_layout()

        # Lưu biểu đồ ra file PNG trong thư mục Plot_metrics
        output_png = os.path.join(plot_dir, f'{metric}_comparison.png')
        plt.savefig(output_png, dpi=300, bbox_inches='tight')
        plt.close(fig) # Đóng figure để giải phóng bộ nhớ
        print(f"✅ Đã lưu biểu đồ: {output_png}")

if __name__ == '__main__':
    main()
