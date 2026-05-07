@echo off
setlocal
chcp 65001 >nul

cd /d "%~dp0..\..\..\..\..\.."

python "causal_chain\test_v6\step3_summary_l2brief_to_S1\step1_group\refine\find_related_l2_overlap_woPossibleRelatedId_complete_gptog.py" ^
  --input_dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete_gptog\chunk_num_2\merge_similar_thresh_0.7\gpt-5.3-chat-latest" ^
  --output_dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete_gptog_refine\chunk_num_2\merge_similar_thresh_0.7\gpt-5.3-chat-latest" ^
  --api_key "" ^
  --base_url "https://api.vectorengine.ai/v1" ^
  --judge_model "gpt-4.1-mini" ^
  --fix_model "gpt-5.3-chat-latest" ^
  --rerun_model "gpt-5.3-chat-latest" ^
  --selected_models "gpt-5.3-chat-latest" "gemini-3.1-pro-preview" ^
  --processes 20 ^
  --overwrite

endlocal
