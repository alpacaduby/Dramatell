@echo off
chcp 65001 >nul
set SCRIPT_FILE="causal_chain\test_v6\step4_summary_S1_to_S2\step1_group\refine\find_related_S1.py"
python "%SCRIPT_FILE%" ^
--input_dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2_v1\step1_find_related_summary_S1\find_related_summary_S1\chunk_size_30000_overlap_2000" ^
--output_dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step1_find_related_summary_S1\find_related_summary_S1_refine\chunk_size_30000_overlap_2000" ^
--api_key "" ^
--base_url "https://api.vectorengine.ai/v1" ^
--judge_model "gpt-4.1-mini" ^
--fix_model "gpt-5.3-chat-latest" ^
--rerun_model "gpt-5.3-chat-latest" ^
--selected_models "gpt-5.3-chat-latest" "gemini-3.1-pro-preview" ^
--processes 20 ^
--overwrite
echo.
echo ==============================================
echo                     鎵ц瀹屾垚
echo ==============================================
pause