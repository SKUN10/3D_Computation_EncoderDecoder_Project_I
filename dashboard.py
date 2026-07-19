import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import os

def main():
    # Thư mục Output model SNN nằm cùng cấp với Final_Project_I_EDABK
    csv_file = r'E:\HUST20252\Project I\Autoencoder\Final_Project_I_EDABK\Output model SNN\metrics_comparison.csv'
    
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

    # ---------------------------------------------------------
    # 2. Khởi tạo Khung Dashboard (2 hàng, 2 cột)
    # ---------------------------------------------------------
    fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(26, 14))
    fig.suptitle('DASHBOARD ĐÁNH GIÁ HIỆU NĂNG KIẾN TRÚC SNN', fontsize=26, fontweight='bold', y=0.98)
    
    # Làm phẳng mảng axes (từ 2D thành 1D) để dễ dàng lặp qua
    axes = axes.flatten()

    for idx, metric in enumerate(metrics):
        ax = axes[idx]
        
        # Reshape data cho metric hiện tại
        pivot_df = df.pivot(index='Layer', columns='Scenario', values=metric)
        pivot_df = pivot_df.reindex(columns=cols)
        pivot_df = pivot_df.reindex(layer_order)

        # Vẽ biểu đồ
        pivot_df.plot(kind='bar', ax=ax, color=colors, width=0.8, edgecolor='black', linewidth=1)

        ax.set_title(titles[metric], fontsize=16, fontweight='bold', pad=10)
        ax.set_xlabel('Các Lớp (Layers)', fontsize=13)
        ax.set_ylabel(metric, fontsize=13)
        
        ax.tick_params(axis='x', rotation=15, labelsize=11)
        ax.tick_params(axis='y', labelsize=11)
        ax.grid(axis='y', linestyle='--', alpha=0.7)
        ax.legend(title='Cấu hình Kiến trúc', fontsize='11', title_fontsize='12')

        # In giá trị lên cột và lưu lại giá trị max để mở rộng trục Y
        max_y_val = 0
        for p in ax.patches:
            height = p.get_height()
            if not np.isnan(height) and height > 0:
                max_y_val = max(max_y_val, height)
                ax.annotate(f'{int(height):,}',
                            (p.get_x() + p.get_width() / 2., height),
                            ha='center', va='bottom',
                            fontsize=10, color='black', xytext=(0, 3),
                            textcoords='offset points', rotation=90)
        
        # Mở rộng trục Y thêm 35% để chữ xoay 90 độ không bị cắt lẹm khỏi đồ thị
        ax.set_ylim(0, max_y_val * 1.35)

    # ---------------------------------------------------------
    # 3. Ẩn các ô subplot không dùng nếu số lượng metrics ít hơn số ô
    # ---------------------------------------------------------
    for ax in axes[len(metrics):]:
        ax.set_visible(False)

    # Tối ưu khoảng trắng giữa các biểu đồ
    plt.tight_layout(rect=[0, 0, 1, 0.95])

    # Lưu biểu đồ Dashboard ra file PNG
    output_png = os.path.join(plot_dir, 'Dashboard_Metrics_2x2.png')
    plt.savefig(output_png, dpi=300, bbox_inches='tight')
    plt.close(fig)
    print(f"✅ Đã lưu Dashboard biểu đồ tại: {output_png}")

if __name__ == '__main__':
    main()