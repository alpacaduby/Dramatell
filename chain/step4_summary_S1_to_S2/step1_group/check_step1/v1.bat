@echo off
setlocal EnableDelayedExpansion

set "SCRIPT_DIR=%~dp0"
for %%I in ("%SCRIPT_DIR%..\..\..\..\..") do set "ROOT_DIR=%%~fI"

cd /d "%ROOT_DIR%"
if errorlevel 1 exit /b 1

set "PY_SCRIPT=causal_chain\test_v6\step4_summary_S1_to_S2\step1_group\check_step1\v1.py"
set "RERUN_BAT=causal_chain\test_v6\run_v2\zhenhuanzhuan\step4\step1\find_related_S1_v2.bat"
set "REPORT_PATH=causal_chain\test_v6\step4_summary_S1_to_S2\step1_group\check_step1\last_check_report.json"

if not exist "%PY_SCRIPT%" (
    echo Python check script not found: %PY_SCRIPT%
    exit /b 1
)

call :run_check
set "RC=%errorlevel%"

if "%RC%"=="0" exit /b 0
if "%RC%"=="3" goto :interactive

echo Step4 step1 check failed with exit code %RC%
exit /b %RC%

:interactive
echo.
echo More than half of the files are still dirty after the second scan.
echo Report: %REPORT_PATH%
echo Previous step bat: %RERUN_BAT%
echo Bad files:
py -3 -c "import json,sys; p=sys.argv[1]; data=json.load(open(p,'r',encoding='utf-8')); files=data.get('bad_files', []); print('\n'.join('- ' + str(x.get('path','')) for x in files if x.get('path'))) if files else print('- (none)')" "%REPORT_PATH%"
echo 1. rerun step4 step1 bat and then check again
echo 2. continue to next step directly
choice /c 12 /n /m "Select [1/2]: "

if errorlevel 2 (
    echo Continue to next step by user choice.
    exit /b 0
)

echo Rerunning producer bat by user choice: %RERUN_BAT%
call "%RERUN_BAT%"
if errorlevel 1 exit /b %errorlevel%

call :run_check
set "RC=%errorlevel%"
if "%RC%"=="3" goto :interactive
exit /b %RC%

:run_check
echo Running %PY_SCRIPT%
py -3 "%PY_SCRIPT%" ^
    --input-dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step1_find_related_summary_S1\find_related_summary_S1_inchunk_v2\chunk_size_20000_overlap_2000\gemini-3.1-pro-preview" ^
    --input-path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step3_summary\find_related_l2_overlap_woPossibleRelatedId_complete_gptog_refine\chunk_num_2\merge_similar_thresh_0.7\step2_sorted_by_first\step2_0.6_1.6_0.7_\v3\gpt-5.3-chat-latest" ^
    --chunk-size 20000 ^
    --overlap 2000 ^
    --rerun-bat "%RERUN_BAT%" ^
    --root-dir "%ROOT_DIR%" ^
    --max-rerun-times 1 ^
    --report-path "%REPORT_PATH%"
exit /b %errorlevel%
