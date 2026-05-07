@echo off
chcp 65001 > nul
setlocal enabledelayedexpansion

:: 瀹氫箟Python鑴氭湰璺緞锛堝鏋滆剼鏈笉鍦ㄥ綋鍓嶇洰褰曪紝璇蜂慨鏀逛负缁濆璺緞锛?
set "PYTHON_SCRIPT=causal_chain\test_v6\step2_implicit_info\step1_extract_related_info_from_background\v1_2_args_gptog.py"

:: 妫€鏌ython鑴氭湰鏄惁瀛樺湪
if not exist "!PYTHON_SCRIPT!" (
    echo 閿欒锛氭湭鎵惧埌Python鑴氭湰 "!PYTHON_SCRIPT!"
    echo 璇锋鏌ヨ剼鏈矾寰勬槸鍚︽纭?
    pause
    exit /b 1
)


:: 鎵цPython鑴氭湰骞朵紶閫掓墍鏈夊弬鏁?
python "!PYTHON_SCRIPT!" ^
    --api-key "" ^
    --l2_brief_path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process\l2_brief.json" ^
    --l3_detail_path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process\l3_detail.json" ^
    --l4_detail_path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process\l4_detail.json" ^
    --output-dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step2_implicit_info\step1_extract_related_info_from_background\v1_2" ^
    --tag "l3" ^
    --base-url "https://api.vectorengine.ai/v1" ^
    --model "claude-sonnet-4-5-20250929-thinking" ^
    --max-workers 10

:: 妫€鏌ユ墽琛岀粨鏋?
if %errorlevel% equ 0 (
    echo 鑴氭湰鎵ц鎴愬姛锛?
) else (
    echo 鑴氭湰鎵ц澶辫触锛岄敊璇爜锛?errorlevel%
)

pause
endlocal