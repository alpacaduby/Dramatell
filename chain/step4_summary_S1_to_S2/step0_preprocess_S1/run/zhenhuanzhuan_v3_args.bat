@echo off
chcp 65001 >nul
echo ==============================================
echo     step4 step0 preprocess S1 (v1_args)
echo ==============================================
echo.

set "SCRIPT_FILE=causal_chain\test_v6\step4_summary_S1_to_S2\step0_preprocess_S1\v1_args.py"

python "%SCRIPT_FILE%" ^
--input-dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step3_summary\find_related_l2_overlap_woPossibleRelatedId_complete_gptog_refine\chunk_num_2\merge_similar_thresh_0.7\step2_sorted_by_first\step2_0.6_1.6_0.7_\v3\gpt-5.3-chat-latest" ^
--save-path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step0_preprocess_S1\S1_info.json"

echo.
echo ==============================================
echo                    执行完成
echo ==============================================
pause
