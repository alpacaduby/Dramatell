@echo off
chcp 65001 >nul


:: 銆愪慨鏀硅繖閲屻€戝皢 your_script.py 鏇挎崲涓轰綘鐨勫疄闄匬ython鑴氭湰鏂囦欢鍚?
python causal_chain\test_v6\step5_summary_S2_to_S3\step1_similar_summary\merge_similar_summary.py ^
--input-dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step3_summary\chunk_size_30000_overlap_2000\step2_sorted_by_first\step2_0.6_1.5_0.7\v3_refine\gemini-3.1-pro-preview" ^
--save-dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3_tmp\step1_similar_summary\chunk_size_30000_overlap_2000\step2_sorted_by_first_v1" ^
--chunk-size 30000 ^
--overlap 0 ^
--group-model "gpt-5.3-chat-latest" ^
--merge-model "gpt-5.3-chat-latest" ^
--pool-size 20 ^
--batch-limit 5 ^
--api-key "" ^
--base-url "https://api.vectorengine.ai/v1"

echo.
echo ==============================================
echo                  鎵ц瀹屾垚
echo ==============================================
pause