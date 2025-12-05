使用 **YOLOv8** 框架对老鼠识别数据集进行训练  通过训练的老鼠检测数据集的权重，推理识别检测老鼠 
@[toc]
以下文字及代码仅供参考学习使用。

老鼠识别数据集
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/aba90b0203d8428fbb0317dc143bf66d.png)

**1分类，mouse 图片共1078张原始图片。数据集按7：2：1分配。其中 训练集754张图片，测试集215张，验证集108张图片。 。mAP到达96.9 。 该数据包含原始图片，xml，和yolo的txt格式。**
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/265a534f23b6433683d87dfc992b49e7.png)

 **老鼠识别数据集** 含 1078 张标注图像（类别为 `mouse`），并且已经划分好了训练集、验证集和测试集。以下是使用 **YOLOv8** 框架对该数据集进行训练的完整指南，包括：

- 数据准备
- 创建 `data.yaml`
- YOLOv8 模型训练代码
- 推理与结果展示
- 性能评估
- 模型导出

---

## ✅ 一、数据集结构确认

确保你的数据集目录结构如下：

```
mouse_dataset/
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

每张图片对应一个 `.txt` 格式的标签文件，内容格式如下：

```
0 x_center y_center width height
```

其中：
- `0` 表示类别 ID（只有一个类别：`mouse`）
- `x_center`, `y_center`, `width`, `height` 都是相对于图像宽高的比例值（0~1）

---

## 📄 二、创建 `data.yaml` 文件

在项目根目录下创建一个名为 `mouse_data.yaml` 的配置文件：

```yaml
# mouse_data.yaml

train: ./mouse_dataset/images/train
val: ./mouse_dataset/images/val
test: ./mouse_dataset/images/test

nc: 1  # 类别数量
names: ['mouse']  # 类别名称
```

---

## 🛠️ 三、安装依赖环境

推荐使用 Ultralytics 官方实现的 YOLOv8：

```bash
pip install ultralytics opencv-python
```

---

## 🚀 四、训练模型（Python 脚本）

你可以使用以下 Python 脚本来加载模型并开始训练：

```python
from ultralytics import YOLO

# 加载预训练的 YOLOv8n 模型（nano 版本适合小数据集）
model = YOLO('yolov8n.pt')  # 也可以用 yolov8s.pt / yolov8m.pt 等

# 开始训练
results = model.train(
    data='mouse_data.yaml',     # 数据集配置文件路径
    epochs=100,                 # 训练轮数
    imgsz=640,                  # 图像尺寸
    batch=16,                   # 批大小（根据显存调整）
    name='mouse_yolo_train',   # 训练输出目录名
    project='mouse_detector'   # 项目文件夹名
)
```

> ⚠️ 注意：
> - 如果你没有 GPU，可以加参数 `device='cpu'`
> - 可以通过 `plots=True` 查看训练过程中的 mAP、loss 曲线等

---

## 🔍 五、推理测试一张图片

训练完成后，可以用训练好的权重文件对单张图片进行预测：

```python
# 加载最佳权重
model = YOLO('runs/detect/mouse_yolo_train/weights/best.pt')

# 对单张图片进行推理
results = model.predict(source='mouse_dataset/images/val/your_image.jpg', show=True, conf=0.25)

for result in results:
    boxes = result.boxes
    print(boxes)  # 打印检测框信息
```

---

## 🎥 六、实时视频流或摄像头检测

如果你想要在摄像头或视频中实时检测老鼠，可以使用以下代码：

```python
# 使用摄像头
cap = cv2.VideoCapture(0)

while cap.isOpened():
    ret, frame = cap.read()
    if not ret:
        break

    results = model(frame)
    annotated_frame = results[0].plot()

    cv2.imshow('Mouse Detection', annotated_frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
```

---

## 📊 七、性能评估（验证集）

你可以使用以下命令对验证集进行评估：

```bash
yolo task=detect mode=val model=runs/detect/mouse_yolo_train/weights/best.pt data=mouse_data.yaml
```

这将输出：
---![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/7f3a938a8f624524a187db580c08e1a1.png)


## 📦 八、模型导出为 ONNX / TensorRT / TFLite 等格式

YOLOv8 支持多种格式导出，便于部署到不同平台：

```bash
yolo export model=runs/detect/mouse_yolo_train/weights/best.pt format=onnx
```

支持的格式有：

| 格式 | 命令 |
|------|------|
| ONNX | `format=onnx` |
| TensorRT | `format=engine` |
| TensorFlow SavedModel | `format=saved_model` |
| TFLite | `format=tflite` |
| CoreML | `format=coreml` |

---

## 📁 九、训练结果保存路径说明

训练完成后，YOLO 会自动将以下内容保存在 `runs/detect/mouse_yolo_train/` 目录中：

```
runs/detect/mouse_yolo_train/
├── weights/
│   ├── best.pt       # 最佳权重
│   └── last.pt       # 最后一次 epoch 的权重
├── results.csv       # 每轮的指标记录
├── results.png       # 指标曲线图
└── train_batch*.jpg  # 训练时增强后的样本图像
```

以上文字及代码仅供参考学习使用。
