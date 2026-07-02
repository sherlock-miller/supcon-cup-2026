# 中控杯 赛道一·赛题2 — 算法服务

2026年第二届"中控杯"智能制造挑战赛，赛道一「AI赋能」赛题2「工业多模态感知与无人化智能操作」参赛算法服务。

**队伍**: 汪汪队 | **学校**: 浙江大学 | **初赛**: 2026年7月4日

---

## 测试成绩

最近一次平台实测（2026-06-24）：

| 题型 | L1 | L2 | L3 | 小计 |
|------|----|----|-----|------|
| 场景分类 | **4.8/4.8** | **6/6** | **7.2/7.2** | **18/18** |
| 文字识别 | **4.8/4.8** | **6/6** | 0/7.2 | **10.8/18** |
| 目标检测 | 0/6 | 0/7.8 | 0/10.2 | **0/24** |
| **合计** | | | | **28.8/60** |

+ 在线答题（满分40，待评委评简答题）

---

## 项目结构

```
├── algo_service/                  # 算法服务（核心）
│   ├── app.py                     # FastAPI 主服务 (/health + /infer)
│   ├── config.py                  # 所有固定类别、配置
│   ├── requirements.txt           # Python 依赖
│   ├── 启动-汪汪队算法服务.bat     # Windows 一键启动
│   ├── models/
│   │   ├── classifier.py          # CLIP ViT-B/32 零样本分类
│   │   ├── detector.py            # YOLOv8n + 启发式台灯检测
│   │   └── ocr_engine.py          # EasyOCR + 后处理纠错
│   └── utils/
│       └── image_utils.py         # 图片加载、预处理、台灯亮度检测
├── 预热.py                         # 开赛前预热所有模型（约40秒）
├── 基准测试.py                     # 用官方示例图测试准确率
└── README.md
```

## 技术方案

### 场景分类（classify）— 8类，得分 18/18

使用 **CLIP ViT-B/32** 零样本分类，混合中英文 prompt 模板取平均 embedding。无需训练数据，泛化能力强。

8个类别：办公室、公园、街道、商场、厨房、卧室、图书馆、体育馆

关键设计：
- 每类 3 个 prompt 模板（中英文混合），取 embedding 均值
- 推理速度：~40ms（模型预热后）
- 已知在平台实测中全部正确

### 文字识别（ocr）— 得分 10.8/18

使用 **EasyOCR** 中英文混合识别 + 后处理纠错。

后处理管线：
1. 去除前导/尾随垃圾符号
2. 冒号后空格清理（`型号: KF` → `型号:KF`）
3. 全转大写（工业铭牌规范）
4. 数字/字母混淆修复（`8OOW` → `800W`，O 在数字旁→0）
5. 配合平台 `normalize_rules` 做最终规范化

L1（干净铭牌）和 L2（标准印刷标签）可获得满分。L3（重度反光/污渍工业铭牌）仍是瓶颈，EasyOCR 在极端条件下识别不准。

### 目标检测（detect）— 得分 0/24（待解决）

使用 **YOLOv8n** COCO 预训练模型覆盖 8 类（人/汽车/自行车/手机/水杯/笔记本电脑/沙发/狗），台灯用亮度+形状启发式检测。

9个类别：人、汽车、自行车、手机、水杯、笔记本电脑、台灯、沙发、狗

当前问题：detect 的首要风险不是字段结构，而是**赛前权重未落地**或**题图 URL 拉取失败**。当前服务已改为显式暴露这些错误，不再返回误导性的占位点。仍需继续关注：
1. YOLOv8n + COCO 预训练与平台题库分布不匹配
2. 图片 URL 下载异常（需进一步排查日志）
3. 本地权重缺失或损坏导致 detect 被自动下线

下一步改进方向：换 Grounding DINO 等开放词汇检测模型。

---

## 快速开始

### 环境要求
- Python 3.8+
- classify 首次加载需能访问 HuggingFace（否则设 `HF_ENDPOINT=https://hf-mirror.com`）
- detect 赛前需准备本地权重 `algo_service/weights/detect_yolov8n.pt`

### 安装与启动

```powershell
# 1. 进入目录
cd algo_service

# 2. 创建虚拟环境
python -m venv .venv
.venv\Scripts\activate

# 3. 安装依赖（首次约 5-10 分钟）
pip install -r requirements.txt

# 4. 赛前准备检测权重（只需一次）
python ..\准备检测权重.py

# 5. 启动服务
python app.py
# 或双击: 启动-汪汪队算法服务.bat
```

服务监听 `http://127.0.0.1:8000`，API 文档见 `http://127.0.0.1:8000/docs`。

### 开赛前预热（必须！）

首次启动后模型从磁盘加载需约 40 秒，直接测试会超时。务必先预热：

```powershell
python ..\预热.py
```

预热完成后所有模型驻留内存，推理延迟 < 3 秒。

### 基准测试

```powershell
python ..\基准测试.py
```

`detect` 基准测试会同时覆盖 `base64` 和 `url` 两种输入链路，用本地临时静态服务模拟平台题图 URL。

---

## API 接口（与平台契约严格一致）

### GET /health

```json
{"status": "ok", "supported_tasks": ["classify", "ocr", "detect"]}
```

当本地缺少 `weights/detect_yolov8n.pt` 时，`supported_tasks` 会动态降为 `["classify", "ocr"]`，避免平台误判 detect 已接入。

### POST /infer

请求：
```json
{
  "request_id": "eval-xxx",
  "session_id": "team-xxx",
  "task_type": "classify|detect|ocr",
  "image": {"format": "url|base64", "data": "..."},
  "meta": {
    "class_names": ["..."],
    "coord_mode": "pixel",
    "normalize_rules": {"trim_space": true, "case_insensitive": false},
    "infer_T_max_ms": 15000
  }
}
```

响应：
- classify → `{"request_id":"...", "task_type":"classify", "ok":true, "result":{"label":"办公室"}, "elapsed_ms":40, "message":""}`
- detect → `{"request_id":"...", "task_type":"detect", "ok":true, "result":{"targets":[{"label":"水杯","cx":320.0,"cy":240.0,"score":0.96}]}, "elapsed_ms":400, "message":""}`
- ocr → `{"request_id":"...", "task_type":"ocr", "ok":true, "result":{"text":"电压220V"}, "elapsed_ms":500, "message":""}`

详细数据契约见平台《附件1-选手端算法说明文件》。

---

## 平台操作流程

```
1. 终端运行 python 预热.py（约40秒，等显示"所有模型就绪"）
2. 浏览器登录 https://zkbc2026-chusai.supcon.com
   账号: 17816321281
3. 赛程概况 → 填网关地址 http://127.0.0.1:8000 → 保存
4. 开赛与计时 → 确认四项自检全绿 → 开始计时
5. 在线答题 → 60题答完 → 交卷
6. 开赛与计时 → 进入视觉评测阶段
7. 视觉评测 → 9个"开始"按钮逐个点击
```

**注意**：必须严格按顺序，先预热再开赛。每个槽有 2 次机会，取最高分。

---

## 已知限制

| 问题 | 影响 | 原因 | 解决方向 |
|------|------|------|---------|
| 目标检测全 0 分 | 丢 24 分 | YOLO+COCO 与题库不匹配 | 换 Grounding DINO 开放词汇检测 |
| OCR L3 重度反光 | 丢 7.2 分 | 工业铭牌表面磨损+强反光 | 更强的去反光预处理或更高精度 OCR |
| 台灯检测不准 | detect L3 | COCO 不含台灯类 | Grounding DINO 可直接输入中文"台灯" |
| 首次请求超时 | 开赛首测 | 模型从磁盘加载 | 预热脚本已解决 |

---

## 依赖清单

```
fastapi, uvicorn, pydantic        # Web 框架
torch, torchvision                # 深度学习基础
transformers                      # CLIP 模型（约 600MB）
ultralytics                       # YOLOv8n（约 6MB）
easyocr                           # 文字识别（首次启动下载模型约 100MB）
opencv-python, Pillow, numpy      # 图像处理
```
