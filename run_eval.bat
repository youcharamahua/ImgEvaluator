@echo off
REM ====================================================================
REM ImgEvaluator - Windows 快速启动脚本
REM ====================================================================
REM 使用方法:
REM   run_eval.bat [图像文件夹] [输出文件夹] "文本描述"
REM 
REM 示例:
REM   run_eval.bat ./images ./results "a beautiful landscape"
REM ====================================================================

setlocal enabledelayedexpansion

REM 配置 Python 路径
set PYTHON_EXE=F:\Anaconda3\envs\pytorch\python.exe

REM 检查参数
if "%~1"=="" (
    echo 用法：run_eval.bat [图像文件夹] [输出文件夹] "文本描述"
    echo 示例：run_eval.bat ./images ./results "a beautiful landscape"
    echo.
    echo 或使用交互式模式（直接回车）:
    set /p INPUT_DIR="请输入图像文件夹路径："
    set /p OUTPUT_DIR="请输入输出文件夹路径："
    set /p TEXT="请输入文本描述："
) else (
    set INPUT_DIR=%~1
    set OUTPUT_DIR=%~2
    set TEXT=%~3
)

REM 验证输入
if "!INPUT_DIR!"=="" (
    echo 错误：未提供图像文件夹路径
    exit /b 1
)

if "!OUTPUT_DIR!"=="" (
    echo 错误：未提供输出文件夹路径
    exit /b 1
)

if "!TEXT!"=="" (
    echo 错误：未提供文本描述
    exit /b 1
)

REM 检查 Python 是否存在
if not exist "!PYTHON_EXE!" (
    echo 错误：找不到 Python: !PYTHON_EXE!
    echo 请确认 Anaconda pytorch 环境已正确安装
    exit /b 1
)

REM 显示配置
echo.
echo ====================================================================
echo ImgEvaluator - 图像评估工具
echo ====================================================================
echo.
echo 配置信息:
echo   Python: !PYTHON_EXE!
echo   图像文件夹：!INPUT_DIR!
echo   输出文件夹：!OUTPUT_DIR!
echo   文本描述：!TEXT!
echo.

REM 运行评估
echo 开始评估...
echo.

"!PYTHON_EXE!" run_all_evals.py ^
    --input_dir "!INPUT_DIR!" ^
    --output_dir "!OUTPUT_DIR!" ^
    --text "!TEXT!" ^
    --log_level INFO

REM 检查执行结果
if %ERRORLEVEL% EQU 0 (
    echo.
    echo ====================================================================
    echo 评估完成！
    echo ====================================================================
    echo.
    echo 结果保存在：!OUTPUT_DIR!
    echo 日志文件在：logs\ 目录
    echo.
    echo 按任意键查看结果文件...
    pause > nul
    explorer "!OUTPUT_DIR!"
) else (
    echo.
    echo ====================================================================
    echo 评估失败，请检查错误信息
    echo ====================================================================
    echo.
    echo 常见问题:
    echo   1. 图像文件夹路径不正确
    echo   2. 未安装 openai-clip 库
    echo   3. 图像文件夹中没有 PNG/JPG 图像
    echo.
    echo 解决方案:
    echo   1. 确认图像文件夹路径正确
    echo   2. 运行：pip install git+https://github.com/openai/CLIP.git
    echo   3. 查看 logs\ 目录下的详细日志
    echo.
)

endlocal
