@echo off
chcp 65001 > nul
setlocal enabledelayedexpansion

set "PYTHON_EXE=python"
set "SCRIPT_FILE=causal_chain\test_v6\step2_implicit_info\step1_extract_related_info_from_background\refine\v1_2_args_judge.py"
set "RESULT_ROOT=causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
set "INPUT_DIR=%RESULT_ROOT%\step2_implicit_info\step1_extract_related_info_from_background\v1_2\l3\claude-sonnet-4-6"
set "OUTPUT_DIR=%RESULT_ROOT%\step2_implicit_info\step1_extract_related_info_from_background\v1_2_refine\l3\claude-sonnet-4-6"



if not exist "%SCRIPT_FILE%" (
    echo Script not found: "%SCRIPT_FILE%"
    pause
    exit /b 1
)

if not exist "%INPUT_DIR%" (
    echo Input dir not found: "%INPUT_DIR%"
    pause
    exit /b 1
)

if not exist "%OUTPUT_DIR%" (
    mkdir "%OUTPUT_DIR%"
)

echo Running refine for zhenhuanzhuan...
python "%SCRIPT_FILE%" ^
  --api-key "" ^
  --input_dir "%INPUT_DIR%" ^
  --l2_brief_path "%RESULT_ROOT%\step1_data_process\l2_brief.json" ^
  --l3_detail_path "%RESULT_ROOT%\step1_data_process\l3_detail.json" ^
  --l4_detail_path "%RESULT_ROOT%\step1_data_process\l4_detail.json" ^
  --output-dir "%OUTPUT_DIR%" ^
  --tag "l3" ^
  --base-url "https://api.vectorengine.ai/v1" ^
  --model "gpt-4.1-mini" ^
  --replace_model "claude-sonnet-4-5-20250929-thinking" ^
  --max-workers 10

if errorlevel 1 (
    echo Refine failed. Exit code: %errorlevel%
    pause
    exit /b 1
) else (
    echo Refine finished. Output: %OUTPUT_DIR%
    pause
    exit /b 0
)
