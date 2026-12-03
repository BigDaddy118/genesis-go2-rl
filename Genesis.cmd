@echo off
title Genesis World - Go2 沙盒
cd /d "%~dp0"

set "PYTHONUTF8=1"
set "PY=%~dp0.venv\Scripts\python.exe"
set "GS=%~dp0.venv\Scripts\gs.exe"
set "REPO=%~dp0sandbox\genesis-world"

if not exist "%PY%" (
    echo [错误] 找不到 .venv\Scripts\python.exe
    echo 工作区可能被移动或删除了。
    pause
    exit /b 1
)

:menu
cls
echo ================================================================
echo    Genesis World  -  Unitree Go2 沙盒
echo ================================================================
echo.
echo   [1]  打开 Go2 交互窗口     静态检视，可以摆姿势看结构
echo   [2]  演示场景                Franka 机械臂 + 地面
echo   [3]  快速训练验证            512 环境 x 5 轮（约 2 分钟）
echo   [4]  正式训练 2048           推荐先用这个
echo   [5]  正式训练 4096           官方默认，显存可能不够
echo   [6]  评测并观看              加载 checkpoint 开窗口看它走
echo   [7]  后空翻                  官方预训练权重，不用训练
echo   [8]  TensorBoard             训练曲线
echo   [9]  冒烟测试                检查环境是否完好
echo   [A]  打开工作区目录
echo   [0]  退出
echo.
set "pick="
set /p "pick=请输入编号: "

if /i "%pick%"=="1" goto go2_launch
if /i "%pick%"=="2" goto play_demo
if /i "%pick%"=="3" goto train_quick
if /i "%pick%"=="4" goto train_2048
if /i "%pick%"=="5" goto train_4096
if /i "%pick%"=="6" goto eval_watch
if /i "%pick%"=="7" goto backflip
if /i "%pick%"=="8" goto tensorboard
if /i "%pick%"=="9" goto smoke
if /i "%pick%"=="a" goto open_folder
if /i "%pick%"=="0" exit /b 0

echo.
echo 输入无效，重新选择。
timeout /t 1 >nul
goto menu

:go2_launch
echo.
echo [1] 打开 Go2 交互窗口 ... 关掉窗口即可返回
"%GS%" launch urdf/go2/urdf/go2.urdf
goto done

:play_demo
echo.
echo [2] 演示场景 ... 关掉窗口即可返回
"%GS%" play
goto done

:train_quick
echo.
echo [3] 快速训练：512 环境 x 5 轮
"%PY%" sandbox\run.py train -b 512 --max-iterations 5
goto done

:train_2048
echo.
echo [4] 正式训练：2048 环境 x 101 轮
echo 提示：日志目录 logs\go2-walking 会被覆盖。做对比实验请用 -e 换名字。
"%PY%" sandbox\run.py train -b 2048
goto done

:train_4096
echo.
echo [5] 正式训练：4096 环境 x 101 轮
echo 提示：8GB 显存可能不够，如果报 CUDA out of memory 请回到 [4]。
"%PY%" sandbox\run.py train -b 4096
goto done

:eval_watch
echo.
echo [6] 评测并观看 - 会打开窗口，关掉窗口即退出
echo.
echo 可用的实验：
for /d %%d in ("%REPO%\logs\*") do @echo    %%~nxd
echo.
set "exp=go2-walking"
set /p "exp=输入实验名 [默认 go2-walking]: "
if "%exp%"=="" set "exp=go2-walking"
if exist "%REPO%\logs\%exp%" goto eval_have
echo.
echo 找不到实验 [%exp%]，返回菜单。
goto done
:eval_have
echo.
echo %exp% 下的 checkpoint：
dir /b "%REPO%\logs\%exp%\model_*.pt" 2>nul
echo.
set "ckpt="
set /p "ckpt=输入 checkpoint 编号 [默认 100]: "
if "%ckpt%"=="" set "ckpt=100"
"%PY%" sandbox\run.py eval -e %exp% --ckpt %ckpt%
goto done
:backflip
echo.
echo [7] 后空翻（预训练权重，直接看）
set "bf=single"
set /p "bf=选 single 还是 double [默认 single]: "
if "%bf%"=="" set "bf=single"
"%PY%" sandbox\run.py backflip -e %bf% -v
goto done

:tensorboard
echo.
echo [8] 启动 TensorBoard，浏览器打开 http://localhost:6006
echo 按 Ctrl+C 停止。
"%PY%" -m tensorboard.main --logdir "%REPO%\logs"
goto done

:smoke
echo.
echo [9] 冒烟测试
"%PY%" sandbox\smoke_test2.py
goto done

:open_folder
start "" explorer "%~dp0"
goto menu

:done
echo.
echo ----------------------------------------------------------------
pause
goto menu
