@echo off
chcp 65001 >nul
echo ==============================================
echo        step4: 鏌ユ壘澶氫釜summary_S1涔嬮棿鐨勫叧绯?
echo ==============================================
echo.

:: ========== 璇蜂慨鏀逛负浣犵殑Python鑴氭湰鏂囦欢鍚?==========
set "SCRIPT_FILE=causal_chain\test_v6\step4_summary_S1_to_S2\step1_group\find_related_S1.py"
:: ==================================================

python "%SCRIPT_FILE%" ^
--input-dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step3_summary\find_related_l2_overlap_woPossibleRelatedId_complete_gptog\chunk_num_2\merge_similar_thresh_0.7\step2_sorted_by_first\step2_0.5_1.6_0.7\gpt-5.3-chat-latest" ^
--save-dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step1_find_related_summary_S1\find_related_summary_S1_inchunk_tmp" ^
--chunk-num 60 ^
--model_list "gpt-5.3-chat-latest" "claude-sonnet-4-5-20250929-thinking" "claude-3-7-sonnet-20250219-thinking" ^
--pool-size 20 ^
--api-key "" ^
--base-url "https://api.vectorengine.ai/v1" ^
--chunk-size 20000 ^
--overlap 2000

echo.
echo ==============================================
echo                  鎵ц瀹屾垚
echo ==============================================
pause