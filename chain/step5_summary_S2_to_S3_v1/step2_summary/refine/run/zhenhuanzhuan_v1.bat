@echo off
setlocal

cd /d "%~dp0..\..\..\..\..\.."

python causal_chain\test_v6\step5_summary_S2_to_S3\step2_summary\refine\v1.py ^
  --input_dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step2_summary\target_total_chars_60000\gemini-3.1-pro-preview" ^
  --output_dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step2_summary\target_total_chars_60000_refine\gemini-3.1-pro-preview" ^
  --api_key "" ^
  --base_url "https://api.vectorengine.ai/v1" ^
  --fix_model "gpt-4.1-mini" ^
  --rerun_model "gpt-5.3-chat-latest" ^
  --processes 20 ^
  --overwrite

endlocal
