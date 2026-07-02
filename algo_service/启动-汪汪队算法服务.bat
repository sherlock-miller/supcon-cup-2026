@echo off
chcp 65001 >nul
title 汪汪队 - 中控杯算法服务

echo ============================================
echo   汪汪队 中控杯 算法服务
echo   赛道一 赛题2: 外操无人化
echo ============================================
echo.

cd /d "%~dp0"

if "%ALGO_PYTHON%"=="" (
    set PYTHON_EXE=python
) else (
    set PYTHON_EXE=%ALGO_PYTHON%
    echo [环境] 使用 ALGO_PYTHON: %ALGO_PYTHON%
)

:: 检查 Python
%PYTHON_EXE% --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] 未找到 Python，请先安装 Python 3.8+
    pause
    exit /b 1
)

if "%ALGO_PYTHON%"=="" (
    :: 创建虚拟环境（如不存在）
    if not exist ".venv" (
        echo [初始化] 创建虚拟环境...
        python -m venv .venv
    )

    :: 激活虚拟环境
    call .venv\Scripts\activate.bat

    :: 安装依赖
    echo [检查] 安装依赖...
    pip install -r requirements.txt -q --disable-pip-version-check
    set PYTHON_EXE=python
)

:: 创建权重目录
if not exist "weights" mkdir weights
if not exist ".runtime" mkdir .runtime
if not exist ".runtime\ultralytics" mkdir .runtime\ultralytics
if not exist ".runtime\matplotlib" mkdir .runtime\matplotlib
if not exist ".runtime\huggingface" mkdir .runtime\huggingface
if not exist ".runtime\huggingface\hub" mkdir .runtime\huggingface\hub
if not exist ".runtime\huggingface\transformers" mkdir .runtime\huggingface\transformers
if not exist ".runtime\easyocr" mkdir .runtime\easyocr
if not exist ".runtime\easyocr\models" mkdir .runtime\easyocr\models
if not exist ".runtime\easyocr\user_network" mkdir .runtime\easyocr\user_network
set YOLO_CONFIG_DIR=%cd%\.runtime\ultralytics
set MPLCONFIGDIR=%cd%\.runtime\matplotlib
set HF_HOME=%cd%\.runtime\huggingface
set HF_HUB_CACHE=%cd%\.runtime\huggingface\hub
set TRANSFORMERS_CACHE=%cd%\.runtime\huggingface\transformers
set EASYOCR_MODULE_PATH=%cd%\.runtime\easyocr
set KMP_DUPLICATE_LIB_OK=TRUE
set PYTHONUTF8=1
set PYTHONIOENCODING=utf-8

:: 检查检测权重是否已就位
if not exist "weights\detect_yolov8n.pt" (
    echo [错误] 未找到检测权重: weights\detect_yolov8n.pt
    echo [提示] 请先将 detect_yolov8n.pt 放到 algo_service\weights\
    pause
    exit /b 1
)

:: 启动服务
echo.
echo [启动] 算法服务: http://127.0.0.1:8000
echo [文档] API 文档: http://127.0.0.1:8000/docs
echo.
%PYTHON_EXE% app.py

pause
