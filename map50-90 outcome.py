# 只留这一个，服务器专用
import matplotlib
matplotlib.use('Agg')

import pandas as pd
import matplotlib.pyplot as plt

# 下面放你原来的绘图代码
matplotlib.rcParams['font.sans-serif'] = ['Times New Roman']
matplotlib.rcParams['font.family'] = 'sans-serif'
matplotlib.rcParams['axes.unicode_minus'] = False

# 读取 CSV 文件
data = pd.read_csv(r'/root/autodl-tmp/yolov11/ultralytics-yolo11-main_2/runs/train/eours/results.csv')
data_1 = pd.read_csv(r'/root/autodl-tmp/yolov11/ultralytics-yolo11-main_2/runs/train/mm-mid/results.csv')
data_2 = pd.read_csv(r'/root/autodl-tmp/yolov11/ultralytics-yolo11-main_2/runs/train/AKConv/results.csv')
data_3 = pd.read_csv(r'/root/autodl-tmp/yolov11/ultralytics-yolo11-main_2/runs/train/DIMB/results.csv')
data_4 = pd.read_csv(r'/root/autodl-tmp/yolov11/ultralytics-yolo11-main_2/runs/train/GCBAM/results.csv')
data_5 = pd.read_csv(r'/root/autodl-tmp/yolov11/ultralytics-yolo11-main_2/runs/train/LSCD/results.csv')
data_6 = pd.read_csv(r'/root/autodl-tmp/yolov11/ultralytics-yolo11-main_2/runs/train/MogaBlock/results.csv')
data_7 = pd.read_csv(r'/root/autodl-tmp/yolov11/ultralytics-yolo11-main_2/runs/train/OREPA/results.csv')
data_8 = pd.read_csv(r'/root/autodl-tmp/yolov11/ultralytics-yolo11-main_2/runs/train/SDI/results.csv')
print(
    f"数据长度: "
    f"Ours={len(data)}, "
    f"Baseline={len(data_1)}, "
    f"AKConv={len(data_2)}, "
    f"DIMB={len(data_3)}, "
    f"GCBAM={len(data_4)}, "
    f"LSCD={len(data_5)}, "
    f"MogaBlock={len(data_6)}, "
    f"OREPA={len(data_7)}, "
    f"SDI={len(data_8)}, "
    f"(总最长={max([len(data), len(data_1), len(data_2), len(data_3), len(data_4), len(data_5), len(data_6), len(data_7),len(data_8)])}, "")"
)

# 去除列名首尾空格
data.columns = data.columns.str.strip()
data_1.columns = data_1.columns.str.strip()
data_2.columns = data_2.columns.str.strip()
data_3.columns = data_3.columns.str.strip()
data_4.columns = data_4.columns.str.strip()
data_5.columns = data_5.columns.str.strip()
data_6.columns = data_6.columns.str.strip()
data_7.columns = data_7.columns.str.strip()
data_8.columns = data_8.columns.str.strip()

# 获取 'metrics/mAP50-95(B)' 列的数据
mAP_5095_data = data['metrics/mAP50-95(B)']
mAP_5095_data_1 = data_1['metrics/mAP50-95(B)']
mAP_5095_data_2 = data_2['metrics/mAP50-95(B)']
mAP_5095_data_3 = data_3['metrics/mAP50-95(B)']
mAP_5095_data_4 = data_4['metrics/mAP50-95(B)']
mAP_5095_data_5 = data_5['metrics/mAP50-95(B)']
mAP_5095_data_6 = data_6['metrics/mAP50-95(B)']
mAP_5095_data_7 = data_7['metrics/mAP50-95(B)']
mAP_5095_data_8 = data_8['metrics/mAP50-95(B)']


# 绘制曲线
plt.figure(figsize=(12, 8))

plt.plot(mAP_5095_data, label='Ours', color='red', linewidth=1, linestyle='-', marker='o', markersize=5, markevery=20)
plt.plot(mAP_5095_data_1, label='Baseline', color='green', linewidth=1, linestyle='--', marker='^', markersize=5, markevery=10)
plt.plot(mAP_5095_data_2, label='AKConv', color='limegreen', linewidth=1, linestyle='-.', marker='d', markersize=5, markevery=10)
plt.plot(mAP_5095_data_3, label='DIMB', color='blue', linewidth=1, linestyle='-.', marker='s', markersize=5, markevery=10)
plt.plot(mAP_5095_data_4, label='GCBAM', color='black', linewidth=1, linestyle=':', marker='D', markersize=5, markevery=10)
plt.plot(mAP_5095_data_5, label='LSCD', color='orange', linewidth=1, linestyle='-', marker='*', markersize=5, markevery=10)
plt.plot(mAP_5095_data_6, label='MogaBlock', color='purple', linewidth=1, linestyle='--', marker='p', markersize=5, markevery=10)
plt.plot(mAP_5095_data_7, label='OREPA', color='brown', linewidth=1, linestyle='-.', marker='h', markersize=5, markevery=10)
plt.plot(mAP_5095_data_8, label='SDI', color='magenta', linewidth=1, linestyle='-', marker='v', markersize=5, markevery=10)
# 图例放到右侧外部，放大但不碰曲线
legend = plt.legend(
    loc='lower left',
    bbox_to_anchor=(0.73, 0.0000000000000000000000000000000000000000000000001),
    fontsize=16,
    frameon=True,
    borderpad=0.6,
    labelspacing=0.5,
    handlelength=2.0,
    framealpha=0.15   # 背景透明度，越小越透明
)

legend.get_frame().set_edgecolor('gray')   # 边框颜色淡一点
legend.get_frame().set_linewidth(0.8)      # 边框细一点

# 添加坐标轴标签
plt.xlabel('Epoch', fontsize=30)
plt.ylabel(r'$mAP$50-95', fontsize=30)

# 网格线
plt.grid(True)

# 放大x/y轴刻度数字字体大小
plt.tick_params(axis='both', which='major', labelsize=30)

# 强制完整生成x轴轮次标签
max_epochs = max([
    len(mAP_5095_data), len(mAP_5095_data_1), len(mAP_5095_data_2), len(mAP_5095_data_3),
    len(mAP_5095_data_4), len(mAP_5095_data_5), len(mAP_5095_data_6), len(mAP_5095_data_7),
    len(mAP_5095_data_8)
])
plt.xticks(range(0, max_epochs, 40))

# 给右侧图例留空位
plt.tight_layout(rect=[0, 0, 0.80, 1])

# 保存图像到同目录下
plt.savefig('2-MAP50-95.png', dpi=300, bbox_inches='tight')

# 显示图像
plt.show()