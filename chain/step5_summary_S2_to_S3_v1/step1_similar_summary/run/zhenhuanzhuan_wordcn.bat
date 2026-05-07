@echo off
chcp 65001 >nul
setlocal

set "SCRIPT=causal_chain\test_v6\step5_summary_S2_to_S3\step1_similar_summary\wordcnt.py"
set "INPUT_DIR_1=causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step1_similar_summary\step4_chunk_size_30000_overlap_0\merge\gpt-5.3-chat-latest"
set "INPUT_DIR_2=causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step1_similar_summary\chunk_size_30000_overlap_2000\step2_sorted_by_first\step4_chunk_size_30000_overlap_0\merge\gemini-3.1-pro-preview"

echo ==============================================
echo Model 1: gpt-5.3-chat-latest
echo Input Dir: %INPUT_DIR_1%
echo ==============================================
py -3 "%SCRIPT%" --input-dir "%INPUT_DIR_1%"
if errorlevel 1 goto :error

echo.
echo ==============================================
echo Model 2: gemini-3.1-pro-preview
echo Input Dir: %INPUT_DIR_2%
echo ==============================================
py -3 "%SCRIPT%" --input-dir "%INPUT_DIR_2%"
if errorlevel 1 goto :error

echo.
echo ==============================================
echo 执行完成
echo ==============================================
pause
exit /b 0

:error
echo.
echo ==============================================
echo 执行失败，请检查上面的报错信息
echo ==============================================
pause
exit /b 1
