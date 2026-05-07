@echo off
chcp 65001 >nul
setlocal

set "PYTHON=py -3"
set "SCRIPT=causal_chain\test_v6\step3_summary_l2brief_to_S1\step3_summary\refine\v1.py"

%PYTHON% %SCRIPT% ^
  --input_dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step3_summary\find_related_l2_overlap_woPossibleRelatedId_complete_gptog\chunk_num_2\merge_similar_thresh_0.7\step2_sorted_by_first\step2_0.5_1.6_0.7_\v2\gpt-5.3-chat-latest" ^
  --output_dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step3_summary\find_related_l2_overlap_woPossibleRelatedId_complete_gptog_refine\chunk_num_2\merge_similar_thresh_0.7\step2_sorted_by_first\step2_0.5_1.6_0.7_\v2\gpt-5.3-chat-latest" ^
  --api_key "" ^
  --base_url "https://api.vectorengine.ai/v1" ^
  --judge_model "gpt-4.1-mini" ^
  --fix_model "gpt-5.3-chat-latest" ^
  --rerun_model "gpt-5.2-chat" ^
  --processes 20 ^
  --overwrite

endlocal
