@echo off
python causal_chain\test_v6\check_file_num\check_save_all.py ^
  --input-dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step3_summary\v4_wo_merge_small_theme_refine\gpt-5.3-chat-latest" ^
  --exit-code-on-missing 2
exit /b %errorlevel%
