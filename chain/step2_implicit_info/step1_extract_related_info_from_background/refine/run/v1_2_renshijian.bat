@echo off
chcp 65001 > nul 2>&1  # 璁剧疆鍛戒护琛岀紪鐮佷负UTF-8锛岄伩鍏嶄腑鏂囪矾寰勫拰鍙傛暟涔辩爜

:: ==============================================
:: 閰嶇疆鍖哄煙 - 鍙牴鎹疄闄呮儏鍐典慨鏀逛互涓嬪弬鏁?
:: ==============================================
:: Python瑙ｉ噴鍣ㄨ矾寰勶紙宸叉坊鍔犲埌绯荤粺鐜鍙橀噺鍒欑洿鎺ュ啓python锛屽惁鍒欏～瀹屾暣璺緞濡侰:\Python310\python.exe锛?
set "PYTHON_EXE=python"
:: 浣犵殑Python鑴氭湰鏂囦欢鍚嶏紙璇锋浛鎹负瀹為檯鐨勮剼鏈枃浠跺悕锛屼緥濡俥xtract_related_info.py锛?
set "SCRIPT_FILE=causal_chain\test_v6\step2_implicit_info\step1_extract_related_info_from_background\refine\v1_2_args.py"
:: ==============================================

:: 妫€鏌ython鐜鏄惁鍙敤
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
set "OUTPUT_DIR=causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step2_implicit_info\step1_extract_related_info_from_background\v1_2_refine\l3\claude-3-7-sonnet-20250219"
if not exist "%OUTPUT_DIR%" (
    mkdir "%OUTPUT_DIR%"
    echo 宸茶嚜鍔ㄥ垱寤鸿緭鍑虹洰褰曪細%OUTPUT_DIR%
)

:: 鎵цPython鑴氭湰锛堝寘鍚墍鏈夋渶鏂伴厤缃殑鍙傛暟锛?
echo 寮€濮嬭繍琛岃剼鏈紝浣跨敤妯″瀷锛歡pt-4.1锛屾渶澶ц繘绋嬫暟锛?0...
%PYTHON_EXE% "%SCRIPT_FILE%" ^
  --api-key "" ^
  --input_dir "causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step2_implicit_info\step1_extract_related_info_from_background\v1_2\l3\claude-3-7-sonnet-20250219" ^
  --l2_brief_path "causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l2_brief.json" ^
  --l3_detail_path "causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l3_detail.json" ^
  --l4_detail_path "causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l4_detail.json" ^
  --output-dir "causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step2_implicit_info\step1_extract_related_info_from_background\v1_2_refine\l3\claude-3-7-sonnet-20250219" ^
  --tag "l3" ^
  --base-url "https://api.pumpkinaigc.online/v1/" ^
  --model "gpt-4.1" ^
  --max-workers 10

:: 妫€鏌ヨ剼鏈墽琛岀粨鏋?
if errorlevel 1 (
    echo 鑴氭湰杩愯澶辫触锛佽妫€鏌ュ弬鏁伴厤缃垨鑴氭湰閫昏緫
    pause
    exit /b 1
) else (
    echo 鑴氭湰杩愯鎴愬姛锛佺粨鏋滃凡淇濆瓨鍒拌緭鍑虹洰褰曪細%OUTPUT_DIR%
    pause
    exit /b 0
)