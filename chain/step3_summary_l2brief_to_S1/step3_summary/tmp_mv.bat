@echo off
chcp 65001 >nul
echo 正在自动创建目标路径...

:: ===================== 配置你的路径 =====================
:: 源文件所在路径（最后带\表示文件夹，要移动整个文件夹）
set "source_path=causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step2_merge_group\find_related_l2_overlap_woPossibleRelatedId_complete_gptog\chunk_num_2\merge_similar_thresh_0.7\step2_sorted_by_first\step2_0.5_1.6_0.7\gpt-5.3-chat-latest"
:: 目标根路径（md会自动创建所有子文件夹）
set "target_path=causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step3_summary\find_related_l2_overlap_woPossibleRelatedId_complete_gptog\chunk_num_2\merge_similar_thresh_0.7\step2_sorted_by_first\step2_0.5_1.6_0.7\gpt-5.3-chat-latest"
:: ========================================================

:: 【关键】自动创建目标文件夹（递归创建所有层级，不存在则新建）
md "%target_path%"

echo 开始移动文件...
:: 执行移动命令
move "%source_path%" "%target_path%\"

echo 操作完成！
pause