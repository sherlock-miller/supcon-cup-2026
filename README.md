# 中控杯 赛道一·赛题2 — 算法服务

2026年第二届"中控杯"智能制造挑战赛，赛道一「AI赋能」赛题2「工业多模态感知与无人化智能操作」参赛算法服务。

**队伍**: 汪汪队 | **学校**: 浙江大学

---

## 项目结构

```
├── algo_service/           # 算法服务（核心）
│   ├── app.py              # FastAPI 主服务 (/health + /infer)
│   ├── config.py           # 所有固定类别、配置
│   ├── requirements.txt    # Python 依赖
│   ├── 启动-汪汪队算法服务.bat  # Windows 一键启动
│   ├── models/
│   │   ├── classifier.py   # CLIP ViT-B/32 零样本场景分类（8类）
│   │   ├── detector.py     # YOLOv8n + 启发式 目标检测（9类）
│   │   └── ocr_engine.py   # EasyOCR 文字识别
│   └── utils/
│       └── image_utils.py  # 图片加载、预处理、台灯检测
├── 预热.py                  # 开赛前一键预热所有模型
├── 基准测试.py              # 用官方示例图测试模型准确率
└── README.md
```

## 技术方案

### 场景分类（classify）— 8类
使用 CLIP ViT-B/32 零样本分类，混合中英文 prompt 模板投票。无需训练数据。

8个类别：办公室、公园、街道、商场、厨房、卧室、图书馆、体育馆

### 目标检测（detect）— 9类
使用 YOLOv8n COCO 预训练模型覆盖 8 类，台灯用亮度形状启发式检测。

9个类别：人、汽车、自行车、手机、水杯、笔记本电脑、台灯、沙发、狗

判分方式：中心点是否落入参考框（非 IoU），因此只需 `targets[{label, cx, cy}]`。

### 文字识别（ocr）
使用 EasyOCR 中英文混合识别，CLAHE 预处理增强对比度。针对工业铭牌/仪表场景。

## 快速开始

### 环境要求
- Python 3.8+
- 网络需能访问 HuggingFace（否则设置 `HF_ENDPOINT=https://hf-mirror.com`）

### 安装与启动

```powershell
# 1. 进入目录
cd algo_service

# 2. 创建虚拟环境
python -m venv .venv
.venv\Scripts\activate

# 3. 安装依赖
pip install -r requirements.txt

# 4. 启动服务
python app.py
# 或双击: 启动-汪汪队算法服务.bat
```

服务默认监听 `http://127.0.0.1:8000`，API 文档见 `http://127.0.0.1:8000/docs`。

### 开赛前预热

首次启动后模型需要从磁盘加载（约 40 秒），直接测试会超时。运行预热脚本提前加载：

```powershell
python ..\预热.py
```

预热完成后所有模型驻留内存，推理延迟 < 3 秒。

### 基准测试

用官方示例图验证三个模型：

```powershell
python ..\基准测试.py
```

## API 接口

### GET /health
```json
{"status": "ok", "supported_tasks": ["classify", "ocr", "detect"]}
```

### POST /infer
请求体统一格式：
```json
{
  "request_id": "eval-xxx",
  "session_id": "team-xxx",
  "task_type": "classify|detect|ocr",
  "image": {"format": "url|base64", "data": "..."},
  "meta": {...}
}
```

- classify 返回: `{"label": "办公室"}`
- detect 返回: `{"targets": [{"label": "水杯", "cx": 320.0, "cy": 240.0, "score": 0.96}]}`
- ocr 返回: `{"text": "电压220V"}`

详细数据契约见平台《附件1-选手端算法说明文件》。

## 已知限制

| 问题 | 影响 | 原因 |
|------|------|------|
| 台灯检测准确率低 | detect L3 | COCO 不含台灯类，启发式在复杂场景失效 |
| OCR 强反光铭牌不佳 | ocr L3 | 工业铭牌表面磨损+反光超出预处理能力 |
| 首次请求超时 | 开赛首测 | 模型需从磁盘加载（预热脚本解决） |

## 依赖清单

```
fastapi, uvicorn, pydantic        # Web 框架
torch, torchvision                # 深度学习基础
transformers                      # CLIP 模型
ultralytics                       # YOLOv8
easyocr                           # 文字识别
opencv-python, Pillow, numpy      # 图像处理
```
