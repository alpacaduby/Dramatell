@echo off
setlocal


python causal_chain\test_v6\step4_summary_S1_to_S2\step3_summary\v3.py ^
  --input-path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step2_merge\chunk_size_30000_overlap_2000\step2_sorted_by_first\step2_0.6_1.5_0.7\merged_related_summary_S1_info.json" ^
  --save-dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step3_summary\chunk_size_30000_overlap_2000\step2_sorted_by_first\step2_0.6_1.5_0.7\v3" ^
  --model "gemini-3.1-pro-preview" ^
  --pool-size 20 ^
  --api-key "" ^
  --base-url "https://api.vectorengine.ai/v1"

endlocal
