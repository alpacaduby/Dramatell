@echo off
python "causal_chain\test_v6\step9_find_related_S2\step2_find_related_S2\v2_prevent_previous_title_personfirst.py" ^
  --input-path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step9_find_related_S2\step1_find_possible_related_S2_based_on_related_S4_id\possible_related_S2_based_on_related_S4_id.json" ^
  --s2-info-path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step0_preprocess_S2\S2_info.json" ^
  --save-dir "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step9_find_related_S2\step2_find_related_S2\v2_prevent_previous_title_personfirst" ^
  --s2-previous-title-path "causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step9_find_related_S2\step1_2_extract_S2_title\v1\s2_id_to_title_up.json" ^
  --model "claude-sonnet-4-6" ^
  --api-key "" ^
  --base-url "https://api.vectorengine.ai/v1" ^
  --pool-size 12
