@echo off
setlocal

cd /d "%~dp0..\..\..\..\.."

python causal_chain\test_v6\step5_summary_S2_to_S3\step3_process_S3\v1.py ^
  --input-dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step1_similar_summary\merge_similar_summary3_refine\step1_chunk_size_30000_overlap_0\merge\gpt-5.3-chat-latest" ^
  --save-path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step3_process_S3\S3_info.json"

endlocal
