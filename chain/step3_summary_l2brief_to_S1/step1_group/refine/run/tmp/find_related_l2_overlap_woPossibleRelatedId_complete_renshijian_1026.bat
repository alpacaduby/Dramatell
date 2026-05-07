@echo off
setlocal enabledelayedexpansion

:: 璁剧疆浣犵殑Python鑴氭湰鏂囦欢鍚?
set PYTHON_SCRIPT=causal_chain\test_v6\step3_level1_summary\step1_group\refine\find_related_l2_overlap_woPossibleRelatedId_complete.py

:: 妫€鏌ヨ剼鏈槸鍚﹀瓨鍦?
if not exist "%PYTHON_SCRIPT%" (
    echo Error: Python script "%PYTHON_SCRIPT%" not found!
    pause
    exit /b
)

echo Starting process with %PYTHON_SCRIPT%...

python "%PYTHON_SCRIPT%" ^
    --input_dir "causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step3_level1_summary\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete\chunk_size_5000\overlap_size_500\merge_similar_thresh_0.7" ^
    --l2_idx_list_path "causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l2_detail_idxlist.json" ^
    --l3_idx_list_path "causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l3_detail_idxlist.json" ^
    --save_level1_dir_base "causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step3_level1_summary\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete_refine\chunk_size_5000\overlap_size_500\merge_similar_thresh_0.7" ^
    --similar_threshold 0.7 ^
    --api_key "" ^
    --base_url "https://api.pumpkinaigc.online/v1/" ^
    --model_list claude-3-7-sonnet-thinking claude-sonnet-4-20250514-thinking ^
    --model gpt-4.1 ^
    --chunk_size 5000 ^
    --overlap_size 500 ^
    --processes 10

echo Process finished.
pause