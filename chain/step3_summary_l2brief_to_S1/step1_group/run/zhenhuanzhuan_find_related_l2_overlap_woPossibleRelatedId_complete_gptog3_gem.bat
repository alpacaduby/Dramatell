@echo off
setlocal

REM Move to repository root (relative to this bat location).
set "SCRIPT_DIR=%~dp0"
pushd "%SCRIPT_DIR%\..\..\..\..\.."

REM Run the gptog2 script with its internal defaults (zhen_huan_zhuan paths).
py -3 causal_chain\test_v6\step3_summary_l2brief_to_S1\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete_gptog3.py ^
  --input_dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step2_implicit_info\step2_summary_implicit_info\v1_allbg_refine\l3\gpt-5.3-chat-latest" ^
  --save_l2_brief_dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step1_group\l2_brief" ^
  --l2_idx_list_path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process\l2_detail_idxlist.json" ^
  --l3_idx_list_path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process\l3_detail_idxlist.json" ^
  --overlap_size 1000 ^
  --chunk_num 2 ^
  --save_level1_dir_base "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete_gptog" ^
  --similar_threshold 0.7 ^
  --api_key "" ^
  --base_url "https://api.vectorengine.ai/v1" ^
  --model_list "gemini-3.1-pro-preview" ^
  --chunk_size 3000 ^
  --processes 50
set "EXIT_CODE=%ERRORLEVEL%"

popd
endlocal & exit /b %EXIT_CODE%
