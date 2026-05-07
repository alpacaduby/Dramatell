@echo off
@REM echo 开始执行Level2 Summary脚本（显式指定所有默认参数）...

python causal_chain\test_v6\step1_data_process\v2.py ^
    --input_path bench_datasets\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025.json ^
    --l4_detail_output causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l4_detail.json ^
    --l4_idx_output causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l4_detail_idxlist.json ^
    --l3_detail_output causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l3_detail.json ^
    --l3_brief_output causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l3_brief.json ^
    --l3_idx_output causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l3_detail_idxlist.json ^
    --l2_detail_output causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l2_detail.json ^
    --l2_idx_output causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l2_detail_idxlist.json ^
    --l2_brief_output causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l2_brief.json

@REM echo 脚本执行完成！
pause
