@echo off
setlocal enabledelayedexpansion

rem Run step2_summary/v1.py with its current default arguments from repo root.
set "REPO_ROOT=%~dp0..\..\..\..\.."
cd /d "%REPO_ROOT%"

chcp 65001 >nul

py causal_chain\test_v6\step5_summary_S2_to_S3\step2_summary\v1.py ^
  --input-dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step1_similar_summary\merge_similar_summary3_refine\step1_chunk_size_30000_overlap_0\merge\gemini-3.1-pro-preview" ^
  --output-dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step2_summary" ^
  --model "gemini-3.1-pro-preview" ^
  --target-total-chars 60000 ^
  --pool-size 20 ^
  --api-key "" ^
  --base-url "https://api.vectorengine.ai/v1"

if errorlevel 1 (
  echo.
  echo [ERROR] step2_summary v1 failed.
  exit /b 1
)

echo.
echo [OK] step2_summary v1 finished.
exit /b 0
