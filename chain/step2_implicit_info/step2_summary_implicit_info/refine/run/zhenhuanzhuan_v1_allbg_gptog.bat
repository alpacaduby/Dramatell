@echo off
chcp 65001 >nul 2>&1  # 璁剧疆鍛戒护琛岀紪鐮佷负UTF-8锛岄伩鍏嶄腑鏂囪矾寰勪贡鐮?

:: ==============================================
:: 閰嶇疆鍖哄煙锛堟牴鎹綘鐨勫疄闄呯幆澧冧慨鏀逛互涓嬪弬鏁帮級
:: ==============================================
set "PYTHON_SCRIPT_PATH=causal_chain\test_v6\step2_implicit_info\step2_summary_implicit_info\refine\v1_allbg_gptog.py"  # 鏇挎崲涓轰綘鐨凱ython鑴氭湰鏂囦欢鍚嶏紙鍚矾寰勶級
set "CONDA_ENV_NAME=base"           # 鏇挎崲涓轰綘鐨刢onda鐜鍚嶏紙濡傛灉涓嶇敤conda鍙敞閲婃琛岋級
@REM set "PYTHON_EXE_PATH=python"            # 鑻ラ渶鎸囧畾Python瑙ｉ噴鍣ㄨ矾寰勶紝鏇挎崲涓哄畬鏁磋矾寰勶紙濡傦細C:\Python310\python.exe锛?

:: ==============================================
:: 鐜婵€娲伙紙鎸夐渶鍚敤锛?
:: ==============================================
:: 婵€娲籧onda鐜锛堝鏋滀娇鐢╟onda锛?
if defined CONDA_ENV_NAME (
    call conda activate %CONDA_ENV_NAME%
    if errorlevel 1 (
        echo 閿欒锛氭棤娉曟縺娲籧onda鐜 %CONDA_ENV_NAME%锛岃妫€鏌ョ幆澧冨悕鏄惁姝ｇ‘
        pause
        exit /b 1
    )
)

:: ==============================================
:: 鎵цPython鑴氭湰锛堝甫鎵€鏈夊弬鏁伴厤缃級
:: ==============================================
echo 寮€濮嬫墽琛岃剼鏈?..
python "%PYTHON_SCRIPT_PATH%" ^
  --api-key "" ^
  --input_dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step2_implicit_info\step2_summary_implicit_info\v1_allbg\l3\gpt-5.3-chat-latest" ^
  --output-dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step2_implicit_info\step2_summary_implicit_info\v1_allbg_refine" ^
  --base-url "https://api.vectorengine.ai/v1" ^
  --model "gpt-4.1-mini" ^
  --replace_model "gpt-5.2-chat-latest" ^
  --max-workers 20

:: 妫€鏌ヨ剼鏈墽琛岀粨鏋?
if errorlevel 1 (
    echo 閿欒锛氳剼鏈墽琛屽け璐ワ紒
    pause
    exit /b 1
) else (
    echo 鎴愬姛锛氳剼鏈墽琛屽畬鎴愶紒
    pause
    exit /b 0
)