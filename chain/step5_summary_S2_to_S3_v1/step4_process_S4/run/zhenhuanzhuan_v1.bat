@echo off
setlocal


py -3 causal_chain\test_v6\step5_summary_S2_to_S3\step4_process_S4\v1.py ^
  --input-dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3_tmp\step2_summary\target_total_chars_60000_refine\gemini-3.1-pro-preview" ^
  --save-path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3_tmp\step4_process_S4\S4_info.json"

endlocal
