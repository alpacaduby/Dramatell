@echo off
set SCRIPT_DIR=%~dp0

python "%SCRIPT_DIR%..\v1_args.py" ^
  --input_dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step1_find_related_summary_S1\find_related_summary_S1_refine\chunk_size_30000_overlap_2000" ^
  --selected_models gpt-5.3-chat-latest gemini-3.1-pro-preview ^
  --merge_similar_thresh 0.6 ^
  --length_ratio_threshold 1.5 ^
  --overlap_ratio_threshold 0.7 ^
  --sort_mode sorted_by_first ^
  --output_dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step2_merge\chunk_size_30000_overlap_2000"
