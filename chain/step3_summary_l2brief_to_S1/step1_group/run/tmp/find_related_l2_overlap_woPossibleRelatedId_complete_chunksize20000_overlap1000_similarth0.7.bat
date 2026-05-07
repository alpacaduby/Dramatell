@echo off
chcp 65001 >nul 2>&1  # 璁剧疆缂栫爜涓篣TF-8锛岄伩鍏嶄腑鏂囪矾寰?鍙傛暟涔辩爜

:: 瀹氫箟Python鑴氭湰璺緞锛堣鏍规嵁浣犵殑瀹為檯鑴氭湰鏂囦欢鍚嶄慨鏀癸級
set "PYTHON_SCRIPT=causal_chain\test_v6\step3_summary_l2brief_to_S1\step1_group\find_related_l2_overlap_woPossibleRelatedId_complete_gptog.py"

:: 妫€鏌ython鏄惁鍙敤
python --version >nul 2>&1
if errorlevel 1 (
    echo 閿欒锛氭湭鎵惧埌Python鐜锛岃纭繚Python宸插畨瑁呭苟娣诲姞鍒扮郴缁烶ATH
    pause
    exit /b 1
)

:: 鎵цPython鑴氭湰锛屼紶鍏ユ墍鏈夐粯璁ゅ弬鏁?
python "%PYTHON_SCRIPT%" ^
--input_dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step2_implicit_info\step2_summary_implicit_info\v1_allbg_refine\l3\gemini-3-pro-preview" ^
--save_l2_brief_dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step1_group\l2_brief" ^
--l2_idx_list_path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process\l2_detail_idxlist.json" ^
--l3_idx_list_path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process\l3_detail_idxlist.json" ^
--overlap_size 1000 ^
--save_level1_dir_base "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step1_group/find_related_l2_overlap_woPossibleRelatedId_complete" ^
--api_key "" ^
--base_url "https://api.vectorengine.ai/v1" ^
--model_list claude-sonnet-4-6 gpt-5.3-chat-latest ^
--chunk_size 20000 ^
--processes 10 ^
--similar_threshold 0.7

@REM --model_list claude-3-7-sonnet-20250219 gemini-3-pro-preview claude-3-7-sonnet-thinking claude-sonnet-4-20250514-thinking  claude-3-7-sonnet-thinking  ^

:: 鎵ц瀹屾垚鍚庣殑鎻愮ず
if errorlevel 1 (
    echo 鑴氭湰鎵ц澶辫触锛?
    pause
    exit /b 1
) else (
    echo 鑴氭湰鎵ц鎴愬姛瀹屾垚锛?
    pause
    exit /b 0
)