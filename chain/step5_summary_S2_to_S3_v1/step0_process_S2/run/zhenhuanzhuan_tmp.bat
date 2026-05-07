@echo off
setlocal enabledelayedexpansion

rem Run preprocess_S2.py with its default arguments from repo root.
set "REPO_ROOT=%~dp0..\..\..\..\.."
cd /d "%REPO_ROOT%"

chcp 65001 >nul

py causal_chain\test_v6\step5_summary_S2_to_S3\step0_process_S2\preprocess_S2.py ^
  --input-dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2_tmp\step3_summary_tmp\chunk_size_30000_overlap_2000\step2_sorted_by_first\step2_0.6_1.5_0.7\v3_refine\gemini-3.1-pro-preview" ^
  --save-path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3_tmp\step0_process_S2\S2_info.json"

if errorlevel 1 (
  echo.
  echo [ERROR] preprocess_S2 failed.
  exit /b 1
)

echo.
echo [OK] preprocess_S2 finished.
exit /b 0
