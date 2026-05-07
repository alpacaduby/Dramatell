@echo off
@REM echo 开始执行Level2 Summary脚本（显式指定所有默认参数）...

python causal_chain\test_v6\step1_data_process\v2_2.py ^
    --input_path bench_datasets\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028.json ^
    --default_output_dir causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step1_data_process
    

@REM echo 脚本执行完成！
pause
