@echo off
chcp 65001 >nul
echo ==============================================
echo          瑙嗛鎽樿鑴氭湰 鑷姩杩愯涓?
echo ==============================================
echo.

:: ===================== 鏍稿績閰嶇疆 =====================
:: 璇峰皢涓嬫柟鐨?浣犵殑鑴氭湰鍚?py 鏇挎崲涓轰綘瀹為檯鐨凱ython鏂囦欢鍚?
set "SCRIPT_NAME=causal_chain\test_v6\step3_summary_l2brief_to_S1\step3_summary\v2.py"
:: ====================================================

python "%SCRIPT_NAME%" ^
--input-path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step2_merge_group\find_related_l2_overlap_woPossibleRelatedId_complete_gptog\chunk_num_2\merge_similar_thresh_0.7\step2_sorted_by_first\step2_0.5_1.6_0.7\merged_related_l2_info.json" ^
--l2_detail_path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process\l2_detail.json" ^
--save-dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step3_summary\find_related_l2_overlap_woPossibleRelatedId_complete_gptog\chunk_num_2\merge_similar_thresh_0.7\step2_sorted_by_first\step2_0.5_1.6_0.7_\v2" ^
--model "gpt-5.3-chat-latest" ^
--pool-size 20 ^
--api-key "" ^
--base-url "https://api.vectorengine.ai/v1"

echo.
echo ==============================================
echo                  鎵ц瀹屾垚
echo ==============================================
pause