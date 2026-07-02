@echo off
chcp 65001 >nul
title 汪汪队 - 中控杯算法服务

echo ============================================
echo   汪汪队 中控杯 算法服务
echo   赛道一 赛题2: 外操无人化
echo ============================================
echo.

cd /d "%~dp0"

:: 检查 Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo [错误] 未找到 Python，请先安装 Python 3.8+
    pause
    exit /b 1
)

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

:: 创建权重目录
if not exist "weights" mkdir weights

:: 检查检测权重
if exist "weights\detect_yolov8n.pt" (
    echo [检查] 已发现检测权重: weights\detect_yolov8n.pt
) else (
    echo [警告] 未发现检测权重: weights\detect_yolov8n.pt
    echo [提示] detect 将不会出现在 /health.supported_tasks 中
    echo [提示] 请先运行根目录的 准备检测权重.py 再比赛
)

:: 启动服务
echo.
echo [启动] 算法服务: http://127.0.0.1:8000
echo [文档] API 文档: http://127.0.0.1:8000/docs
echo.
python app.py

pause
