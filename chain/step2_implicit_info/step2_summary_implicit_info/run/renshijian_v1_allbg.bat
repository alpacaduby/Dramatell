@echo off
chcp 65001 > nul 2>&1  # 璁剧疆鍛戒护琛岀紪鐮佷负UTF-8锛岄伩鍏嶄腑鏂囪矾寰勪贡鐮?

:: ==============================================
:: 閰嶇疆鍖哄煙 - 鍙牴鎹疄闄呮儏鍐典慨鏀逛互涓嬪弬鏁?
:: ==============================================
:: Python瑙ｉ噴鍣ㄨ矾寰勶紙濡傛灉宸叉坊鍔犲埌绯荤粺鐜鍙橀噺锛岀洿鎺ュ啓python鍗冲彲锛?
set "PYTHON_EXE=python"
:: 浣犵殑Python鑴氭湰鏂囦欢鍚嶏紙璇锋浛鎹负瀹為檯鐨勮剼鏈枃浠跺悕锛?
set "SCRIPT_FILE=causal_chain\test_v6\step2_implicit_info\step2_summary_implicit_info\v1_allbg.py"
:: ==============================================

:: 妫€鏌ython鏄惁鍙敤
%PYTHON_EXE% --version > nul 2>&1
if errorlevel 1 (
    echo 閿欒锛氭湭鎵惧埌Python瑙ｉ噴鍣紝璇锋鏌YTHON_EXE閰嶇疆鏄惁姝ｇ‘
    pause
    exit /b 1
)

:: 妫€鏌ヨ剼鏈枃浠舵槸鍚﹀瓨鍦?
if not exist "%SCRIPT_FILE%" (
    echo 閿欒锛氭湭鎵惧埌鑴氭湰鏂囦欢 "%SCRIPT_FILE%"锛岃妫€鏌ユ枃浠跺悕鏄惁姝ｇ‘
    pause
    exit /b 1
)

:: 鍒涘缓杈撳嚭鐩綍锛堝鏋滀笉瀛樺湪锛?
set "OUTPUT_DIR=causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step2_implicit_info\step2_summary_implicit_info\v1_allbg"
if not exist "%OUTPUT_DIR%" (
    mkdir "%OUTPUT_DIR%"
    echo 宸插垱寤鸿緭鍑虹洰褰曪細%OUTPUT_DIR%
)

:: 鎵цPython鑴氭湰锛堝寘鍚墍鏈夋寚瀹氬弬鏁帮級
echo 寮€濮嬭繍琛岃剼鏈?..
%PYTHON_EXE% "%SCRIPT_FILE%" ^
  --api-key "" ^
  --input_dir "causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step2_implicit_info\step1_extract_related_info_from_background\v1_2_refine\l3\claude-3-7-sonnet-20250219" ^
  --output-dir "causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step2_implicit_info\step2_summary_implicit_info\v1_allbg" ^
  --base-url "https://api.pumpkinaigc.online/v1/" ^
  --model "gemini-3-pro-preview" ^
  --max-workers 20

:: 妫€鏌ヨ剼鏈墽琛岀粨鏋?
if errorlevel 1 (
    echo 鑴氭湰杩愯澶辫触锛?
    pause
    exit /b 1
) else (
    echo 鑴氭湰杩愯鎴愬姛锛佺粨鏋滃凡淇濆瓨鍒帮細%OUTPUT_DIR%
    pause
    exit /b 0
)