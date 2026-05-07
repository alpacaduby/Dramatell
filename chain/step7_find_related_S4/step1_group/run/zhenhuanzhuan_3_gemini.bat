@echo off
chcp 65001 >nul
echo ==============================================
echo          姝ｅ湪鎵цPython鍒嗙粍澶勭悊鑴氭湰
echo ==============================================
echo.

:: ===================== 鏍稿績閰嶇疆 =====================
:: 璇峰皢涓嬫柟鐨?your_script.py 鏇挎崲涓轰綘瀹為檯鐨凱ython鑴氭湰鏂囦欢鍚?
:: ====================================================
python causal_chain\test_v6\step7_find_related_S4\step1_group\find_related_S4_multiprocess3.py ^
--input-path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step6_summary_S3_to_S4\step1_summary\target_total_chars_60000_refine\gpt-5.3-chat-latest" ^
--save-dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step7_find_related_S4\step1_group" ^
--chunk-size 40000 ^
--overlap 10000 ^
--batch-limit 10 ^
--model "gemini-3.1-pro-preview" ^
--api-key "" ^
--base-url "https://api.vectorengine.ai/v1" ^
--pool-size 12

echo.
echo ==============================================
echo                  鎵ц瀹屾垚
echo ==============================================
pause