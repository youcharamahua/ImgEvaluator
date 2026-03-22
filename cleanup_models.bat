@echo off
REM 清理旧的模型缓存并重新下载

echo ====================================================================
echo 清理模型缓存
echo ====================================================================
echo.

REM 清理项目目录的 models 文件夹
if exist models (
    echo 删除旧的 models 目录...
    rmdir /s /q models
    echo ✓ models 目录已删除
) else (
    echo ℹ models 目录不存在
)

REM 清理 PyTorch Hub 缓存
echo.
echo 清理 PyTorch Hub 缓存...
if exist %USERPROFILE%\.cache\torch\hub\facebookresearch (
    rmdir /s /q %USERPROFILE%\.cache\torch\hub\facebookresearch
    echo ✓ PyTorch Hub 缓存已清理
) else (
    echo ℹ PyTorch Hub 缓存不存在
)

echo.
echo ====================================================================
echo 清理完成！
echo ====================================================================
echo.
echo 现在可以重新运行下载脚本：
echo   F:\Anaconda3\envs\pytorch\python.exe download_models.py
echo.
pause
