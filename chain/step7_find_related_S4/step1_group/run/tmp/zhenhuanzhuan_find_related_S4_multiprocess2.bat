@echo off
setlocal

python causal_chain\test_v6\step7_find_related_S4\step1_group\find_related_S4_multiprocess2.py ^
  --input-path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3_tmp\step4_process_S4\S4_info.json" ^
  --save-dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step7_find_related_S4\step1_group" ^
  --chunk-size 30000 ^
  --overlap 10000 ^
  --model "gpt-5.3-chat-latest" ^
  --api-key "" ^
  --base-url "https://api.vectorengine.ai/v1" ^
  --pool-size 12 ^
  --batch-limit 1

endlocal
