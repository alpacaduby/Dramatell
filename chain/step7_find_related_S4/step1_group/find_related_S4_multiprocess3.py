import argparse
import copy
import json
import os
import re
import sys
from functools import partial
from multiprocessing.dummy import Pool
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)

from utils import call_llm, get_long_path


# PROMPT_TEMPLATE = """
# 鎴戝皢涓轰綘鎻愪緵涓€涓弿杩拌棰戝唴瀹圭殑瀛楀吀 `info_dict`銆?# # 杈撳叆鏁版嵁鏍煎紡
# - `info_dict` 鐨勬牸寮忎负 `{{idx: id_info}}`銆?# - `idx` 鏄?*鐗囨鐨勫敮涓€瀛楃涓叉爣璇?*锛屾墍鏈夌墖娈垫寜鏃堕棿椤哄簭鎺掑垪锛?*idx涓哄瓧绗︿覆绫诲瀷锛岀粷闈炴暟瀛楋紝绂佹杞崲涓烘暟瀛椼€佺姝㈢缉鍐欍€佺姝㈢紪閫?*銆?# - `id_info` 涓寘鍚瓧娈碉細`caption`锛堢墖娈电洿瑙傛弿杩帮級銆乣implicit_info`锛堥殣鍚俊鎭級銆?
# # 鏍稿績浠诲姟
# 浣犵殑浠诲姟鏄細
# 1.  娣卞叆鍒嗘瀽鏁翠釜 `info_dict`锛屾⒊鐞嗘墍鏈夎棰戠墖娈电殑鏃堕棿绾夸笌鍐呭湪閫昏緫鍏宠仈銆俢aption鍙ユ湯鐨刐]涓殑鏁板瓧琛ㄧず鏃堕棿锛屾暟瀛楄秺灏忥紝鏃堕棿瓒婃棭銆?# 2.  灏嗘墍鏈夌墖娈碉紙`idx`锛夊垎缁勬垚涓嶅悓鐨?*鐙珛閫昏緫浜嬩欢**锛屼弗鏍奸伒瀹堜互涓嬬‖鎬ц姹傦細
#     - 涓烘瘡涓簨浠舵嫙瀹?*鏄庣‘銆佸叿浣撶殑浜嬩欢鎬т富棰?*锛?*涓ョ浣跨敤瀹芥硾涓婚**锛堝鏃朵唬宸ㄥ彉銆佸搴敓娲汇€佺ぞ浼氬彉杩佺瓑锛夛紝蹇呴』鏄叿璞″彲钀藉湴鐨勪富棰橈紙渚嬪锛氫簨浠剁粡杩囷紙濡?A鍜孊鍥犱拱鑿滃彂鐢熶簤鎵с€丄鍙傚姞姣旇禌鐨勫畬鏁磋繃绋嬨€丆鍚慏琛ㄧ櫧骞剁‘瀹氬叧绯汇€佷富瑙掑鎵句涪澶辩殑鐗╁搧锛夈€佹煇鐗╀欢瀵规儏鑺傜殑鎺ㄥ姩浣滅敤锛堝 瀹朵功鍘嗙粡浜嗘暟浠ｄ汉锛夈€佷汉鐗╃殑鍙樺寲锛堝 浜虹墿缁忓巻涓€绯诲垪浜嬫儏鍚庢湁鎵€鎴愰暱锛屼竴绯诲垪浜嬩欢浣撶幇浜嗘煇浜虹殑鏌愮鎬ф牸銆佷袱浜哄叧绯诲彂灞曘€佸嚑涓湁浜ら泦鐨勪汉缁忓巻浜嗕竴浜涗簨鎯咃級锛屽寘鎷絾涓嶉檺浜庝笂杩颁富棰橈級锛?#     - 涓婚鍙互鍦ㄦ湁绾跨储涓茶仈銆佷簰鐩告湁浜ら泦鐨勬儏鍐典笅锛屽寘鍚涓牳蹇冧簨浠讹紝渚嬪锛氣€淎鍜孊鍦ㄨ繍鍔ㄤ細涓婄浉璇嗭紝鍚庝竴璧峰姞鍏ョぞ鍥㈡垚涓哄ソ鍙嬶紝鏈€缁堝緱鍒板啝鍐涒€濓紝娉ㄦ剰杩欏嚑涓簨浠跺潎鍜孉銆丅涓や汉鐩稿叧锛屽鏋滄槸涓€浜涙棤鍏崇殑鏍稿績浜嬫儏锛屼緥濡傦細鈥淎鍜孊鍦ㄨ繍鍔ㄤ細涓婄浉璇嗭紝C鍜孊涓€璧锋墦绡悆鈥濓紝杩欎袱涓富棰樻病鏈変换浣曞叧绯伙紝蹇呴』鍒嗗紑缃楀垪鎴愪袱涓富棰樺拰涓や釜鍒嗙粍銆?#     - 鍦ㄦ弧瓒充簨浠剁浉鍏虫€х殑鍩虹涓婏紝涓€涓富棰樺泭鎷槸浜嬩欢閾惧簲璇ュ敖鍙兘闀匡紝浜嬩欢灏藉彲鑳藉畬鏁达紝渚嬪杈撳叆涓氦浠ｄ簡鏌愪釜涓婚鐩稿叧鐨?浠朵簨鎯咃紝鍒欎笉瑕佸彧缃楀垪涓や欢銆傚鏋滀袱涓富棰樹箣闂存湁浜ら泦锛屽垯杩欎袱涓富棰樺彲浠ヨ繘涓€姝ュ悎骞躲€?#     - 鏋勬垚浜嬩欢鐨勬墍鏈夌墖娈?*蹇呴』100%璐村悎璇ヤ簨浠朵富棰?*锛屾棤鍏炽€佷笉鍖归厤鐨勭墖娈?*缁濆涓嶅垪鍏?*锛屼繚璇佸垎缁勭簿绠€銆佷富棰樼函绮癸紱
#     - 涓€涓富棰樼浉鍏崇殑鐗囨闆嗗悎蹇呴』瀹屾暣锛屼笉鑳藉嚭鐜板拰涓婚鍏崇郴涓嶅ぇ鐨勭墖娈碉紝涓旇緭鍏ヤ腑鎵€鏈夌浉鍏崇殑鐗囨蹇呴』鍦ㄨ闆嗗悎涓€?#     - 涓€涓墖娈靛彲褰掑睘澶氫釜浜嬩欢鍒嗙粍锛屼竴涓簨浠跺彲鍖呭惈涓嶈繛缁殑鐗囨銆?# 3.  鍑嗙‘鍒楀嚭鏋勬垚姣忎釜浜嬩欢鐨勬墍鏈夌墖娈垫爣璇嗐€?# 4.  涓烘瘡涓簨浠舵挵鍐欐€荤粨 (`summary_brief`)锛氬瓧鏁扳増50脳璇ヤ簨浠剁殑鐗囨鏁帮紝閲嶇偣浜や唬鍓ф儏锛岃鐩栨墍鏈夋牳蹇冩儏鑺?缁嗚妭+闅愬惈淇℃伅锛屾爣娉ㄥ搴旂墖娈礗D锛堝ID:xxx锛夈€傞渶瑕佸湪璇ユ€荤粨涓偣鍑哄摢涓墖娈礽d瀵瑰簲鍝釜淇℃伅銆?# 5.  鎸栨帢澶氱淮搴﹂€昏緫閾撅紙鍥犳灉銆佷换鍔°€佷汉鐗┿€佺墿浣撹拷韪級锛岀敓鎴?*瀹屾暣涓斿鏍?*鐨勭墖娈靛垎缁勶紝灏藉彲鑳借鐩栨墍鏈夊悎鐞嗙殑浜嬩欢闆嗗悎銆?# 6.  涓ユ牸蹇界暐鏂囨湰鍙ユ湯鐨勬暟瀛楁爣璇哰0/1/2...]锛?*浠呮牴鎹甶dx鍜屽唴瀹归€昏緫鍒嗙粍**锛屼弗绂佷娇鐢ㄦ暟瀛楁爣璇嗕綔涓哄垎绫讳緷鎹€?
# # 鍒嗙粍涓庢弿杩板己鍒惰鍒?# 1.  **浜嬩欢涓婚瑙勫垯**锛氫富棰樺繀椤诲叿浣撱€佹湁鏄庣‘鐨勮涓?鍏崇郴/杩囩▼锛岀姝㈠娉涚缁熴€?# 2.  **鐗囨鍖归厤瑙勫垯**锛氫粎淇濈暀璐村悎浜嬩欢涓婚鐨勭墖娈碉紝鏃犲叧鐗囨蹇呴』鍓旈櫎锛屼繚璇佸垎缁勭簿绠€銆?# 3.  **閫昏緫鍏宠仈瑙勫垯**锛氬熀浜庡洜鏋溿€佺洰鐨勩€佷汉鐗╂晠浜嬬嚎銆佺墿浣撹拷韪缓绔嬪畬鏁撮€昏緫閾俱€?# 4.  **ID寮哄埗瑙勫垯**锛氫粎浣跨敤杈撳叆涓湡瀹炲瓨鍦ㄧ殑瀛楃涓瞚dx锛屼弗绂佷慨鏀广€佽浆鎹€佺紪閫犮€佹柊澧炪€?
# # 杈撳嚭鏍煎紡瑕佹眰
# 1.  **鍞竴杈撳嚭**锛氫粎杈撳嚭鏍囧噯JSON鍒楄〃锛屾棤浠讳綍棰濆鏂囧瓧銆佽В閲娿€佹爣鐐广€?# 2.  **鍒楄〃鍏冪礌**锛氭瘡涓厓绱犱负瀛楀吀锛屽寘鍚細
#     - "title":浜嬩欢鐨勪腑鏂囦富棰樸€?#     - "caption_id": 瀛楃涓插垪琛紝涓ユ牸浣跨敤杈撳叆鐨勫師濮媔dx锛屾棤淇敼锛?#     - "summary_brief": 浜嬩欢涓枃鎬荤粨锛岀鍚堝瓧鏁拌姹傘€?# 3.  **鏍煎紡绀轰緥**锛?#     杈撳叆: `{{'test_0': {{'caption': 'A鍜孊鍦ㄨ溅涓?}}, 'test_1': {{'caption': 'A鍜孊寮€杞﹀墠寰€鍏洯'}}}}`
#     杈撳嚭: `[{{"title": "A鍜孊寮€杞﹀墠寰€鍏洯", "caption_id": ["test_0", "test_1"], "summary_brief": "test_0涓瑼鍜孊鍚屽杞﹀唴锛宼est_1涓簩浜哄紑杞﹀墠寰€鍏洯锛岃绋嬭繛璐紝缁撲即鍑鸿鐨勪簨浠跺畬鏁村睍寮€"}}]`
# 4.  杈撳嚭蹇呴』涓哄悎娉旿SON锛屾墍鏈夊唴瀹逛负涓枃锛孖D瀹屽叏鍖归厤杈撳叆銆?
# 鐜板湪锛岃澶勭悊浠ヤ笅 info_dict锛?# {info_dict}
# """.strip()


# PROMPT_TEMPLATE = """
# 鎴戝皢涓轰綘鎻愪緵涓€涓弿杩拌棰戝唴瀹圭殑瀛楀吀 `info_dict`銆?# # 杈撳叆鏁版嵁鏍煎紡
# - `info_dict` 鐨勬牸寮忎负 `{{idx: id_info}}`銆?# - `idx` 鏄?*鐗囨鐨勫敮涓€瀛楃涓叉爣璇?*锛屾墍鏈夌墖娈垫寜鏃堕棿椤哄簭鎺掑垪锛?*idx涓哄瓧绗︿覆绫诲瀷锛岀粷闈炴暟瀛楋紝绂佹杞崲涓烘暟瀛椼€佺姝㈢缉鍐欍€佺姝㈢紪閫?*銆?# - `id_info` 涓寘鍚瓧娈碉細`caption`锛堢墖娈电洿瑙傛弿杩帮級銆乣implicit_info`锛堥殣鍚俊鎭級銆?
# # 鏍稿績浠诲姟
# 浣犵殑浠诲姟鏄細
# 1.  娣卞叆鍒嗘瀽鏁翠釜 `info_dict`锛屾⒊鐞嗘墍鏈夌墖娈电殑鏃堕棿绾夸笌鏄鹃殣閫昏緫鍏宠仈銆俢aption鍙ユ湯鐨刐]涓殑鏁板瓧琛ㄧず鏃堕棿鎴筹紝浠呯敤浜庤緟鍔╃悊瑙ｅ厛鍚庨『搴忥紝涓嶄綔涓哄垎绫讳緷鎹€?# 2.  灏嗘墍鏈夌墖娈碉紙`idx`锛夊垎缁勬垚涓嶅悓鐨?*鐙珛閫昏緫绾跨储/鍙欎簨涓婚**锛屼弗鏍奸伒瀹堜互涓嬬‖鎬ц姹傦細
#     - **涓婚蹇呴』鍏蜂綋銆佸叿璞″彲钀藉湴**銆備弗绂佷娇鐢ㄥ娉涜瘝锛堝鈥滄椂浠ｅ彉杩佲€濃€滀汉鐗╂垚闀库€濃€滄儏鎰熺籂钁涒€濓級銆?#     - **寮哄埗瑕嗙洊澶氱淮绾跨储绫诲瀷**锛堝彧瑕佽緭鍏ユ暟鎹瓨鍦ㄧ浉鍏崇棔杩癸紝蹇呴』鐙珛鎴愮粍锛屼笉鍙悎骞跺埌鍔ㄤ綔浜嬩欢閲岋級锛?#       鈶?**鍏蜂綋琛屼负浜嬩欢閾?*锛堝鈥淎鍜孊鍥犱拱鑿滀环鏍煎彂鐢熶簤鎵у苟鎶ヨ鈥濓級锛?#       鈶?**浜虹墿鍏崇郴/鎬佸害婕斿彉閾?*锛堝鈥滃鍐槬鍒濊瀹夐櫟瀹规椂瑷€璇交钄戯紝鍚庡洜鑷韩璺嬫増琚崕濡冨綋浼楄矗缃氾紝鍦颁綅涓庡績鎬佸交搴曢€嗚浆鈥濓級锛?#       鈶?**鏍稿績鐗╀欢/淇℃伅娴佽浆閾?*锛堝鈥滀竴灏佸瘑淇＄粡A鎵嬩紶鑷矪锛孊钘忓尶浜庢棫鍖ｄ腑锛屾渶缁堣C鍙戠幇鈥濓級锛?#       鈶?**浜虹墿鐘舵€?鏉冨姏杞ㄨ抗閾?*锛堝鈥滀富瑙掍粠鏃佽鎬嚘锛岀粡鍘嗕袱娆℃尗璐ュ悗涓诲姩鎻借矗锛屾渶缁堣幏寰楄瘽璇潈鈥濓級銆?#     - **闅愭€у叧鑱斾紭鍏堟彁鍙?*锛氬嵆浣跨墖娈靛湪鏃堕棿涓婁笉杩炵画銆佽〃闈㈣涓烘棤浜ら泦锛屽彧瑕佸瓨鍦ㄦ€佸害瀵规瘮銆佸湴浣嶅崌闄嶃€佹儏鎰熶翰鐤忓彉鍖栥€佺墿鍝佷紡绗斿懠搴旀垨鍥犳灉鍙嶈浆锛?*蹇呴』**鍗曠嫭鎻愮偧涓轰竴鏉＄嫭绔嬩富棰樸€?#     - **绾补鎬у師鍒?*锛氭瀯鎴愭煇鏉＄嚎绱㈢殑鎵€鏈夌墖娈靛繀椤?00%鏈嶅姟浜庤涓婚銆傛棤鍏炽€佸急鍏宠仈鐗囨鍧氬喅鍓旈櫎锛涘悓涓€涓婚涓嬬殑鎵€鏈夌浉鍏崇墖娈靛繀椤诲叏閮ㄧ撼鍏ワ紝涓嶅緱閬楁紡銆?#     - 涓€涓墖娈靛彲鍚屾椂褰掑睘澶氭潯涓嶅悓缁村害鐨勭嚎绱㈠垎缁勶紱涓€鏉＄嚎绱㈠彲鍖呭惈鏃堕棿涓嶈繛缁殑鐗囨銆?#     - 涓婚鍙互鍦ㄦ湁绾跨储涓茶仈銆佷簰鐩告湁浜ら泦鐨勬儏鍐典笅锛屽寘鍚涓牳蹇冧簨浠讹紝渚嬪锛氣€淎鍜孊鍦ㄨ繍鍔ㄤ細涓婄浉璇嗭紝鍚庝竴璧峰姞鍏ョぞ鍥㈡垚涓哄ソ鍙嬶紝鏈€缁堝緱鍒板啝鍐涒€濓紝娉ㄦ剰杩欏嚑涓簨浠跺潎鍜孉銆丅涓や汉鐩稿叧锛屽鏋滄槸涓€浜涙棤鍏崇殑鏍稿績浜嬫儏锛屼緥濡傦細鈥淎鍜孊鍦ㄨ繍鍔ㄤ細涓婄浉璇嗭紝C鍜孊涓€璧锋墦绡悆鈥濓紝杩欎袱涓富棰樻病鏈変换浣曞叧绯伙紝蹇呴』鍒嗗紑缃楀垪鎴愪袱涓富棰樺拰涓や釜鍒嗙粍銆?#     - 鍦ㄦ弧瓒充簨浠剁浉鍏虫€х殑鍩虹涓婏紝涓€涓富棰樺泭鎷槸浜嬩欢閾惧簲璇ュ敖鍙兘闀匡紝浜嬩欢灏藉彲鑳藉畬鏁达紝渚嬪杈撳叆涓氦浠ｄ簡鏌愪釜涓婚鐩稿叧鐨?浠朵簨鎯咃紝鍒欎笉瑕佸彧缃楀垪涓や欢銆傚鏋滀袱涓富棰樹箣闂存湁浜ら泦锛屽垯杩欎袱涓富棰樺彲浠ヨ繘涓€姝ュ悎骞躲€?# 3.  鍑嗙‘鍒楀嚭鏋勬垚姣忔潯绾跨储鐨勬墍鏈夌墖娈垫爣璇嗐€?# 4.  涓烘瘡鏉＄嚎绱㈡挵鍐欐€荤粨 (`summary_brief`)锛氬瓧鏁扳増50脳璇ョ嚎绱㈢殑鐗囨鏁般€?*閲嶇偣鎻ず閫昏緫婕斿彉杩囩▼**锛堝叧绯诲浣曞崌娓?鎭跺寲/鍙嶈浆锛熺墿浠跺浣曟祦杞?鏀瑰彉灞€鍔匡紵鐘舵€佸浣曡浆鎶橈紵锛夈€傚繀椤婚€愪竴鐐规槑瀵瑰簲ID鎵胯浇鐨勫叿浣撴儏鑺傛垨闅愬惈淇℃伅锛岃鏄庡叾鍦ㄩ摼鏉′腑鐨勮妭鐐逛綔鐢ㄣ€?# 5.  **寮哄埗澶氱淮鎸栨帢**锛氳緭鍑轰腑闇€鍚屾椂鍖呭惈鏄炬€т簨浠堕摼涓庨殣鎬у叧绯?鐗╀欢閾撅紝灏藉彲鑳借鐩栨墍鏈夊悎鐞嗕笖鐙珛鐨勫彊浜嬮泦鍚堛€?# 6.  涓ユ牸蹇界暐鏂囨湰鍙ユ湯鐨勬暟瀛楁爣璇哰0/1/2...]锛?*浠呮牴鎹甶dx鍜屽唴鍦ㄩ€昏緫鍒嗙粍**锛屼弗绂佸皢鏃堕棿鎴充綔涓哄垎绫讳緷鎹€?
# # 鍒嗙粍涓庢弿杩板己鍒惰鍒?# 1.  **涓婚鍏疯薄瑙勫垯**锛氭爣棰樺繀椤绘槸鈥滀富璇?鍔ㄤ綔/鍏崇郴/鐗╀欢+婕斿彉缁撴灉/鐘舵€佲€濈殑瀹屾暣鍙ュ紡锛岀姝㈡娊璞″悕璇嶅爢鐮屻€?# 2.  **绮惧噯鍖归厤瑙勫垯**锛氬畞缂烘瘚婊ャ€備粎淇濈暀寮哄叧鑱旂墖娈碉紝鍓旈櫎鍑戞暟鍐呭銆?# 3.  **閫昏緫鑷唇瑙勫垯**锛氬洜鏋滃叧绯汇€佹€佸害杞姌銆佺墿鍝佸姩绾垮繀椤婚棴鐜紝涓嶅厑璁告柇瑁傛垨寮鸿鎷兼帴銆?# 4.  **ID寮哄埗瑙勫垯**锛氫粎浣跨敤杈撳叆涓湡瀹炲瓨鍦ㄧ殑瀛楃涓瞚dx锛屼弗绂佷慨鏀广€佽浆鎹€佺紪閫犮€佹柊澧炪€?
# # 杈撳嚭鏍煎紡瑕佹眰
# 1.  **鍞竴杈撳嚭**锛氫粎杈撳嚭鏍囧噯JSON鍒楄〃锛屾棤浠讳綍棰濆鏂囧瓧銆佽В閲娿€佸墠鍚庣紑銆?# 2.  **鍒楄〃鍏冪礌**锛氭瘡涓厓绱犱负瀛楀吀锛屽寘鍚細
#     - "title": 涓枃绾跨储涓婚锛堥渶绗﹀悎涓婅堪鍥涚淮瑕佹眰锛夈€?#     - "caption_id": 瀛楃涓插垪琛紝涓ユ牸浣跨敤杈撳叆鐨勫師濮媔dx锛岄『搴忔寜閫昏緫鍙戝睍鎺掑垪銆?#     - "summary_brief": 绾跨储涓枃鎬荤粨锛岀鍚堝瓧鏁拌姹傦紝鏄庣‘鏍囨敞ID涓庤妭鐐逛綔鐢ㄣ€?# 3.  **鏍煎紡绀轰緥**锛?#     杈撳叆: `{{'test_0': {{'caption': '澶忓啲鏄ョ灔浜嗗畨闄靛涓€鐪硷紝绁炶壊涓嶅睉[1]'}}, 'test_5': {{'caption': '澶忓啲鏄ュ洜椤舵挒鍗庡琚綒璺紝浣庡ご涓嶈[5]'}}}}`
#     杈撳嚭: `[{{"title": "澶忓啲鏄ュ垵瑙佹椂杞昏瀹夐櫟瀹癸紝鍚庡洜椤舵挒鍗庡鍙楃綒鑰屾皵鐒版敹鏁?, "caption_id": ["test_0", "test_5"], "summary_brief": "test_0灞曠幇澶忓啲鏄ュ垵鏈熷瀹夐櫟瀹圭殑杞绘參鎬佸害锛宼est_5璁板綍鍏跺洜璺嬫増瑙︽€掑崕濡冭缃氳藩鍚庣殑绁炴€佽浆鍙樸€備袱鐗囨褰㈡垚椴滄槑鎬佸害瀵规瘮锛屽畬鏁村嬀鍕掑嚭澶忓啲鏄ヤ粠鍌叉參鍒板彈鎸敹鏁涚殑鍏崇郴/鍦颁綅婕斿彉杞ㄨ抗"}}]`
# 4.  杈撳嚭蹇呴』涓哄悎娉旿SON锛屾墍鏈夊唴瀹逛负涓枃锛孖D瀹屽叏鍖归厤杈撳叆銆?
# 鐜板湪锛岃澶勭悊浠ヤ笅 info_dict锛?# {info_dict}
# """.strip()

PROMPT_TEMPLATE = """
鎴戝皢涓轰綘鎻愪緵涓€涓弿杩拌棰戝唴瀹圭殑瀛楀吀 `info_dict`銆?# 杈撳叆鏁版嵁鏍煎紡
- `info_dict` 鐨勬牸寮忎负 `{{idx: id_info}}`銆?
- `idx` 鏄?*鐗囨鐨勫敮涓€瀛楃涓叉爣璇?*锛屾墍鏈夌墖娈垫寜鏃堕棿椤哄簭鎺掑垪锛?*idx涓哄瓧绗︿覆绫诲瀷锛岀粷闈炴暟瀛楋紝绂佹杞崲涓烘暟瀛椼€佺姝㈢缉鍐欍€佺姝㈢紪閫?*銆?- `id_info` 涓彲鑳藉寘鍚涓嬪瓧娈碉細
  - `caption`: 璇ョ墖娈电殑鎻忚堪銆?  
# 鏍稿績浠诲姟
浣犵殑浠诲姟鏄細
1.  娣卞叆鍒嗘瀽鏁翠釜 `info_dict`锛屾⒊鐞嗘墍鏈夎棰戠墖娈电殑鏃堕棿绾夸笌鍐呭湪閫昏緫鍏宠仈銆俢aption鍙ユ湯鐨刐]涓殑鏁板瓧琛ㄧず鏃堕棿锛屾暟瀛楄秺灏忥紝鏃堕棿瓒婃棭銆?2.  灏嗘墍鏈夌墖娈碉紙`idx`锛夋⒊鐞嗗苟鍒掑垎涓哄鏉?*鐙珛鐨勬晠浜嬬嚎/閫昏緫閾?*銆備负浜嗕繚璇佷富棰樼殑澶氭牱鎬у拰娣卞害锛屼綘**蹇呴』浠庝互涓嬬淮搴?*杩涜鎸栨帢鍜屽垎缁勶紝涓ユ牸閬靛畧浠ヤ笅纭€ц姹傦細

    1锛夊畯瑙備笌寰 
    - 鏍稿績瀹氫箟锛?灏嗛槓杩板悓涓€鏍稿績涓婚鐨勫畯瑙傝儗鏅?姒傚康鎬х墖娈碉紝涓庡叿浣撳睍鐜拌涓婚鐨勫井瑙傛儏鑺?缁嗚妭鐗囨缁勫悎鎴愪竴鏉＄嚎銆傚畠浣撶幇浜嗏€滄€讳笌鍒嗏€濈殑鍏崇郴銆?    - 鍏抽敭鐗瑰緛锛?        瑙嗚鍒囨崲锛?鏁呬簨绾夸細鍦ㄥ叏灞€瑙嗚锛堝鏃朵唬鑳屾櫙銆侀暱鏈熷叧绯汇€侀樀钀ュ绔嬶級鍜屽眬閮ㄧ壒鍐欙紙涓€娆″叿浣撶殑瀵硅瘽銆佷竴涓姩浣溿€佷竴涓満鏅級涔嬮棿鍒囨崲銆?        浜掔浉鍗拌瘉锛?瀹忚鐗囨涓哄井瑙傜墖娈垫彁渚涜儗鏅拰鎰忎箟锛屽井瑙傜墖娈靛垯涓哄畯瑙傜墖娈垫彁渚涘叿浣撱€佺敓鍔ㄧ殑璇佹嵁銆?    - 绀轰緥锛氬畯瑙傝搴︾墖娈典綋鐜颁簡A鍜孊闀挎湡鏁屽鐨勫叧绯伙紝灞€閮ㄨ搴︾墖娈靛垯璇︾粏鎻忚堪浜咥鍜孊鍦ㄤ竴娆″啿绐佷腑鐨勫叿浣撹涓恒€?    
    2锛夊洜鏋滈摼鏉★細浼忕瑪銆佽捣鍥犱笌缁撴灉
    - 鏍稿績瀹氫箟锛?灏嗗湪鎯呰妭涓婂瓨鍦ㄥ墠鍚庨€昏緫鍏宠仈鐨勭墖娈典覆鑱旇捣鏉ワ紝鏋勫缓涓€鏉♀€滃洜涓篈锛屾墍浠锛岃繘鑰屽鑷碈鈥濈殑瀹屾暣浜嬩欢閾俱€?    - 鍏抽敭鐗瑰緛锛?        鏃堕棿椹卞姩锛?鐗囨涔嬮棿閫氬父鏈夋槑纭殑鏃堕棿鍏堝悗椤哄簭銆?        閫昏緫渚濊禆锛?鍚庣画鐗囨鐨勫彂鐢燂紝鏄互鍓嶉潰鐗囨涓哄墠鎻愭垨鐩存帴缁撴灉銆?        鍏宠仈寮哄害锛?鍏崇郴鍙互鏄己鍥犳灉锛堢洿鎺ュ鑷达級锛屼篃鍙互鏄急鍥犳灉锛堝垱閫犱簡鏉′欢/鍙兘鎬э級銆?    - 绀轰緥锛氱墖娈典竴鎻忓啓浜嗕竴灏佷俊鐨勫唴瀹癸紝鐗囨浜屾弿鍐橝鎶婅繖灏佷俊浜ょ粰B锛岀墖娈典笁鎻忓啓B娌℃湁鏀朵俊锛孉寰堜激蹇冦€?    - 绀轰緥锛氱墖娈典竴鎻忓啓A鑰冧笂澶у锛岀墖娈典簩鎻忓啓A鍜孊鍙傚姞绀惧洟锛岀墖娈典笁鎻忓啓A鍦ㄥぇ瀛﹂噷鍜孊鍥犱负鍏磋叮涓€鑷寸粨浜や簡濂藉弸銆傜墖娈典竴鐩告瘮鐗囨浜屼笉鏄壒鍒洿鎺ョ殑鍘熷洜锛屼絾鏄篃灏介噺鎶婅繖涓変釜鐗囨鍒嗘垚涓€缁勩€?    
    3锛変汉鐗╂€ф牸銆佸懡杩愪笌鍏崇郴绾?    - 鎻愬彇浠ョ壒瀹氫汉鐗╃殑鎬ф牸搴曡壊銆佹€ф牸杞彉銆佸懡杩愯捣浼忥紝鎴栦袱浜?澶氫汉鍏崇郴鍙戝睍涓烘牳蹇冪殑涓茶仈绾跨储銆?    -鍏抽敭鐗瑰緛锛?        浜虹墿涓績锛?杩欐潯绾跨储鐨勪富璇案杩滄槸鈥滄煇浜衡€濇垨鈥滄煇鍑犱汉鈥濄€?        鍐呭湪椹卞姩锛?閲嶇偣鍦ㄤ簬灞曠幇浜虹墿鎬ф牸鐨勫叿璞″寲浣撶幇銆佷汉鐗╁唴蹇冪殑鍙樺寲銆佸姩鏈虹殑婕斿彉鎴栧叧绯荤殑鍗囨俯/闄嶆俯銆?        闈炵嚎鎬э細 鍙兘鍖呭惈鍥炲繂銆佸績鐞嗘椿鍔ㄧ瓑锛屼笉瀹屽叏渚濊禆浜庡閮ㄤ簨浠剁殑绾挎€ф帹杩涖€?    - 绀轰緥锛氣€淎鏈€鍒濈湅涓嶈捣B锛屾渶鍚庤棰嗗璐ｇ綒鈥濄€佲€淎涓嶣浠庡垵璇嗚浼氬埌鏈€缁堢粨涓虹敓姝讳箣浜も€濄€佲€淐鍦ㄧ粡鍘嗗娆℃尗鎶樺悗鎬ф牸閫愭笎榛戝寲鐨勮繃绋嬧€濓紝鈥淎澶氭鍜屼汉鍙戠敓鍐茬獊锛屼綋鐜板叾鑷偛鎬ф牸鐨勪簨浠垛€?    
    4锛夋牳蹇冪墿浠?绾跨储娴佽浆绾?    - 鎻愬彇浠ユ煇涓叧閿墿鍝佺殑鍑虹幇銆佷紶閫掋€佷涪澶卞強鍏跺浜虹墿/鎯呰妭浜х敓鐨勮繛閿佸弽搴斾负鏍稿績鐨勪覆鑱旂嚎绱€?    - 绀轰緥锛氣€滀竴灏佸涔﹀湪涓変唬浜轰箣闂寸殑娴佽浆涓庣簿绁炰紶鎵库€濄€佲€滅绉樻棩璁版湰琚彂鐜板悗寮曞彂鐨勪竴绯诲垪瑙ｅ瘑涓庤拷韪€濄€?    
    5锛変换鍔￠┍鍔細鐩爣銆佽繃绋嬩笌闃舵杈炬垚
    - 鏍稿績瀹氫箟锛?鍥寸粫涓€涓槑纭€佸叿浣撶殑浠诲姟鎴栬鍔紝灏嗗叾浠庤鍒掋€佹墽琛屽埌瀹屾垚锛堟垨澶辫触锛夌殑鍚勪釜鍏抽敭闃舵鍜屾楠や覆鑱旇捣鏉ャ€?    - 鍏抽敭鐗瑰緛锛?        鐩爣瀵煎悜锛?鏁存潯绾挎湁涓€涓竻鏅扮殑缁堟瀬鐩爣锛堝鈥滆耽寰楁瘮璧涒€濄€佲€滄壘鍒版煇浜衡€濄€佲€滃畬鎴愭煇涓」鐩€濓級銆?        闃舵鎬э細 鎯呰妭閫氬父鍙互琚垝鍒嗕负鍑嗗銆佹墽琛屻€侀亣鍒伴殰纰嶃€佸厠鏈嶉殰纰嶃€佹渶缁堢粨鏋滅瓑娓呮櫚鐨勯樁娈点€?    - 绀轰緥锛氣€淎鍙傚姞鍏ㄥ浗姣旇禌鐨勫畬鏁村鎴樹笌澶哄啝杩囩▼鈥濄€佲€滀紬浜哄悎鍔涘鎵句涪澶辩殑鍏抽敭璇佹嵁鈥濄€?    
    6锛夋綔钘忓姩鏈轰笌闅愮鍏宠仈
    -  鎸栨帢琛ㄩ潰鎯呰妭涔嬩笅闅愯棌鐨勬繁灞傚姩鏈恒€佺瀵嗗叧绯绘垨闀挎湡鍥捐皨锛屽皢鏆楃ず杩欎簺鈥滄殫绾库€濈殑鐗囨鑱旂郴璧锋潵锛屾彮绀烘晠浜嬬殑鍙︿竴灞傞潰銆?    - 绀轰緥锛氣€淎鏃╁勾璋嬪B涓嶆垚锛屽骞村悗鍙堝B鐨勫瀛愪笅鎵嬶紝浣撶幇浜咥闀挎湡鐨勫浠囧績鐞嗏€?    - 绀轰緥锛?        浼忕瑪 (idx 6): 鍦ㄤ竴娆″叕鍙歌仛浼氫笂锛屽钩鏃ュ拰鍠勭殑鍒樺壇鎬绘剰鍛虫繁闀垮湴瀵逛富瑙掕锛氣€滃勾杞讳汉锛屾湁鏃跺€欓€€涓€姝ユ墠鑳界湅寰楁洿杩溿€傗€?        鏄鹃湶 (idx 14): 涓昏鐨勬牳蹇冮」鐩暟鎹娉勯湶锛岃€岀洃鎺ф樉绀哄垬鍓€诲湪浜嬪彂鍓嶆浘杩涘叆杩囨湇鍔″櫒鏈烘埧銆?        鎻 (idx 25): 鍦ㄤ富瑙掕钁ｄ簨浼氶棶璐ｆ椂锛屽垬鍓€绘嬁鍑轰簡鍙︿竴浠藉畬鏁寸殑鏂规锛屽師鏉ヤ粬鏃╁凡瀵熻瀵规墜鍏徃鐨勯棿璋嶈涓猴紝鏁呮剰鐢ㄦ硠闇茬殑鍋囨暟鎹瀵煎鏂癸紝骞跺埄鐢ㄤ富瑙掔殑鍐插姩鎬ф牸瀹屾垚浜嗘暣涓竷灞€銆?    
    7锛夐暅鍍忕粨鏋勶細骞宠銆佸鐓т笌鍙嶈
    - 鏍稿績瀹氫箟锛?鎵惧嚭鍦ㄧ粨鏋勩€佸満鏅€佹儏鎰熸垨涓婚涓婄浉浼兼垨鐩稿弽鐨勭墖娈碉紝灏嗗畠浠苟缃紝浠ュ舰鎴愬己鐑堢殑瀵规瘮銆佸懠搴旀垨鍙嶈鏁堟灉锛屾繁鍖栦富棰樸€?    - 鍏抽敭鐗瑰緛锛?        缁撴瀯鐩镐技鎬э細 涓や釜鎴栧涓墖娈靛彲鑳藉彂鐢熷湪鐩镐技鐨勫湴鐐广€佹椂闂达紙濡傞兘鏄啲澶╋級锛屾垨鍖呭惈鐩镐技鐨勫姩浣?瀵硅瘽銆?        鍐呮兜宸紓鎬э細 灏界澶栭儴缁撴瀯鐩镐技锛屼絾浜虹墿鐨勫績澧冦€佸叧绯汇€佸澧冨嵈鍙戠敓浜嗗法澶у彉鍖栵紝浠庤€屼骇鐢熸垙鍓у紶鍔涖€?    - 绀轰緥鈥滅涓€骞寸殑鍐ぉ鍜岀涓夊勾鐨勫啲澶╅兘寰堝瘨鍐凤紝绗竴骞村ぇ瀹堕綈鑱氫竴鍫傦紝绗笁骞村嵈娌″嚑涓汉鍥炲銆傗€?    
    8锛夌浉杩戣〃杩扮墖娈?    - 杈撳叆鏉愭枡涓彲鑳藉瓨鍦ㄥ涓唴瀹规暣浣撹涔夊樊涓嶅锛屽彧鏈夌粏寰尯鍒紝灏嗕粬浠悎骞朵负涓€缁勩€傛敞鎰忥紝杩欎釜鍒嗙粍鍙互鍜屽叾浠栧垎缁勫悎骞躲€?    - 绀轰緥锛氳緭鍏ヤ腑鍖呮嫭 0:鈥淎鍜孊涓€璧峰紑杞﹀幓鍟嗗満鈥濓紝1:鈥淏寮€杞﹀甫A鍘诲晢鍦鸿喘鐗┾€濓紝2:鈥淎鍜孊鍦ㄥ晢鍦轰拱浜嗕笢瑗库€濓紝鍓嶄袱涓墖娈垫剰鎬濆樊涓嶅锛岃繖涓変釜鐗囨搴旇閮芥斁鍦ㄤ竴缁勶紝鑰屼笉鏄痆0,2]鍜孾1,2]

    **鏁呬簨绾跨‖鎬х害鏉?*锛?    - **涓ョ浣跨敤瀹芥硾涓婚**锛堝鏃朵唬宸ㄥ彉銆佸搴敓娲汇€佺ぞ浼氬彉杩佺瓑锛夛紝涓婚蹇呴』鍍忎笂杩扮ず渚嬩竴鏍峰叿浣撱€佹湁鏄庣‘鐨勪富浣撳拰璧板悜銆?    - 鏁呬簨绾块摼鏉″簲灏藉彲鑳介暱涓斿畬鏁淬€備緥濡傦紝鍏充簬鈥滃鍐槬鈥濈殑鏁呬簨绾匡紝蹇呴』鎶婂ス娆鸿礋浜恒€佽鍛婂彂銆佽璐ｇ綒鐨勬墍鏈夌浉鍏崇墖娈靛叏閮ㄦ敹褰曪紝涓嶈兘鍙綏鍒椾竴鍗娿€傚鏋滀袱鏉＄嚎鏈夋繁搴︿氦闆嗭紝鍙互鍚堝苟涓轰竴涓洿瀹屾暣鐨勪富棰樸€?    - 鏋勬垚鏁呬簨绾跨殑鎵€鏈夌墖娈?*蹇呴』100%璐村悎璇ヤ富棰?*锛屾棤鍏炽€佷笉鍖归厤鐨勭墖娈?*缁濆涓嶅垪鍏?*锛屼繚璇佸垎缁勭簿绠€銆佷富棰樼函绮广€?    - 涓€涓墖娈靛彲褰掑睘澶氫釜涓嶅悓鐨勬晠浜嬬嚎锛堜緥濡傛煇鐗囨鏃㈠睘浜庣墿浠剁嚎锛屼篃灞炰簬浜虹墿鍏崇郴绾匡級锛屼竴鏉℃晠浜嬬嚎鍙寘鍚笉杩炵画鐨勭墖娈点€?
3.  鍑嗙‘鍒楀嚭鏋勬垚姣忔潯鏁呬簨绾跨殑鎵€鏈夌墖娈垫爣璇嗐€?4.  涓烘瘡鏉℃晠浜嬬嚎鎾板啓鎬荤粨 (`summary_brief`)锛氬瓧鏁扳増50脳璇ュ垎缁勭殑鐗囨鏁帮紝閲嶇偣浜や唬鍓ф儏鑴夌粶锛岃鐩栨墍鏈夋牳蹇冩儏鑺?缁嗚妭+闅愬惈淇℃伅锛?*蹇呴』鏍囨敞瀵瑰簲鐗囨ID锛堝ID:xxx锛?*锛岃鍦ㄦ€荤粨涓槑纭偣鍑哄摢涓墖娈礽d瀵瑰簲鍝釜淇℃伅銆?5.  纭繚杈撳叆鐨勬瘡涓€涓猧dx閮借鍒嗛厤缁欒嚦灏戜竴鏉℃晠浜嬬嚎锛屽鏋滄病鏈夊悎閫傜殑绾匡紝蹇呴』鍗曠嫭鎴愪竴鏉°€?6.  姣忎釜闆嗗悎搴斿綋**灏介噺瀹屾暣**锛屼緥濡傦細杈撳叆涓猴細{{a0:A蹇冩儏涓嶅ソ, a1:A鍦ㄨ彍甯傚満涔拌彍, a2:A鍜岃彍甯傚満鎽婁富鍚垫灦, a3:B鍦ㄥ叕鍙镐笂鐝瓆}锛屽垯[a0,a1,a2]搴斿綋鍒嗕负涓€缁勶紝鍥犱负a0鏆楃ず浜咥鍜屾憡涓诲惖鏋剁殑闂存帴鍘熷洜銆傝浠旂粏鍒嗘瀽涓嶅悓浜嬩欢鐨勫叧鑱旓紝鎵惧嚭瀹屾暣鐨勯€昏緫閾俱€?7. 娉ㄦ剰锛岃緭鍏info_dict` 鐨勬牸寮忎负 `{{idx: id_info}}`銆?caption鐨勫彞鏈腑鍙兘鏈夋暟瀛楁爣璇哰0,1]銆傝繖浜涙暟瀛椾唬琛ㄤ簨浠跺彂鐢熺殑鏃堕棿锛屾暟瀛楄秺灏忔椂闂磋秺鏃┿€傝**鍔″繀涓嶈**鎶婅繖浜涙爣璇嗗綋鍋氬垎绫荤殑鍙傝€冧緷鎹紝璇?*鍔″繀涓嶈**鎶婅繖浜涙爣璇嗗綋鍋氬垎绫荤殑鍙傝€冧緷鎹紝鍙牴鎹甶dx杩涜鍒嗙被锛屽彧鏍规嵁idx杩涜鍒嗙被锛佷緥濡傝緭鍏ヤ负锛?info_dict = {{
    17: {{
        "caption": "鐨囧笣鑳ょ鍓嶅線鏅粊瀹湅鏈涚殗鍚庯紝鍗庡澶囪喅钀界┖锛屼簤瀹犲け璐ワ紝鍐呭績鍏呮弧涓嶇敇涓庢€ㄦ€?[0]",
    }},
    26: {{
        "caption": "閫夌缁撴潫鐢勫瑳涓庣湁搴勬儨鍒紝鐨囧笣瀵圭攧瀣涘績鐢熷叴瓒2]",
    }},
    36: {{
        "caption": "鍗庡寰楃煡鐢勫瑳浣忓瀹夋帓锛屽紑濮嬩富鍔ㄩ拡瀵规柊浜猴紝蹇冪敓涓嶆弧鏆椾腑鎵撳帇[4]",
    }}
}}
濡傛灉浣犺涓?7鍜?6鏈夊叧绯伙紝鍒欏垎缁勫簲琛ㄧず涓篬17,36]锛屼笉鍙互鍐欐垚[0,4]
8.**灏藉彲鑳藉鐨勭敓鎴愮鍚堣姹傜殑鍒嗙粍**銆?

# 鍒嗙粍涓庢弿杩板己鍒惰鍒?1.  **涓婚鍛藉悕瑙勫垯**锛氫富棰樺繀椤诲寘鍚叿浣撶殑浜虹墿/鐗╀欢/琛屼负璧板悜锛岀姝㈠娉涚缁熴€?2.  **鐗囨鍖归厤瑙勫垯**锛氫粎淇濈暀璐村悎褰撳墠鏁呬簨绾夸富棰樼殑鐗囨锛屾棤鍏崇墖娈靛繀椤诲墧闄ゃ€?3.  **浜嬩欢鏋勬垚鐨勭伒娲绘€?*锛?    *   **涓€涓簨浠跺彲浠ョ敱澶氫釜搴忓彿涓嶈繛缁殑鐗囨鏋勬垚銆?*
    *   **涓€涓墖娈典篃鍙互琚鐢ㄤ簬鎻忚堪澶氫釜涓嶅悓鐨勪簨浠躲€?*
4.  **ID寮哄埗鏍￠獙瑙勫垯**锛?    *   浠呬娇鐢╜info_dict`涓?*鐪熷疄瀛樺湪鐨勫瓧绗︿覆idx**锛屼弗绂佺敓鎴愪换浣曡緭鍏ヤ腑娌℃湁鐨勬爣璇嗐€?    *   绂佹灏嗗瓧绗︿覆idx杞崲涓烘暟瀛椼€佺畝鍐欍€佹浛鎹㈠瓧绗︼紝蹇呴』瀹屽叏鍘熸牱澶嶅埗銆?

# 杈撳嚭鏍煎紡瑕佹眰锛坄idx`锛夛紝**蹇呴』涓ユ牸鍘熸牱浣跨敤杈撳叆涓殑瀛楃涓瞚dx锛屼笉寰椾慨鏀广€佽浆鏁板瓧銆佺畝鍐欍€佹柊澧?*銆?1.  **鍞竴杈撳嚭**锛氭渶缁堢殑杈撳嚭蹇呴』鏄竴涓狫SON鏍煎紡鐨勫垪琛?list)銆?2.  **鍒楄〃鍏冪礌**锛氬垪琛ㄤ腑鐨勬瘡涓厓绱犻兘鏄竴涓瓧鍏?dict)锛岃瀛楀吀蹇呴』鍖呭惈浠ヤ笅閿細
    -   `"caption_id"`: (list of strings) 缁勬垚璇ヤ簨浠剁殑鎵€鏈夌墖娈电殑**瀛楃涓叉爣璇嗗垪琛?*锛屼弗鏍煎師鏍蜂娇鐢ㄨ緭鍏dx銆?    -   `"title"`: (string) 璇ヤ簨浠剁殑涓枃涓婚銆傚ぇ绾?0瀛楋紝绠€瑕佷氦浠ｆ牳蹇冧簨浠讹紝濡傛湁蹇呰锛屽彲浠ヤ氦浠ｆ牳蹇冮殣鍚俊鎭€?    -   `"summary_brief"`: (string) 瀵硅浜嬩欢鐨勭畝鐭€荤粨銆傚湪鎬荤粨鏃舵爣娉ㄤ俊鎭嚭澶勶紝鍗充粠鍝釜鐗囨id涓緱鍒拌淇℃伅銆?3.  **鏍煎紡绀轰緥**锛?    -   杈撳叆: `{{'test_0': {{'caption': 'A鍜孊涓婁簡涓€杈嗚豹鍗庤娇杞0]'}}, 'test_1': {{'caption': 'A鍜孊寮€杞﹀墠寰€鍏洯[2]'}}}}`
    -   杈撳嚭: `[{{"caption_id": ["test_0", "test_1"], "title":"AB涔樿溅鍘诲叕鍥?,"summary_brief": "A鍜孊涓€鍚屼箻杞?test_0涓殑[0]锛夛紝寮€杞﹀墠寰€鍏洯锛坱est_1涓殑[2]锛?,}}]`
4.  **涓ユ牸鎬?*锛氶櫎浜嗚繖涓狫SON鏍煎紡鐨勫垪琛ㄥ锛岀粷瀵逛笉瑕佽緭鍑轰换浣曞叾浠栬В閲娿€佽鏄庛€佷粙缁嶆垨浠讳綍鏃犲叧鏂囧瓧銆?5.  **璇█**锛氭墍鏈夎緭鍑哄唴瀹瑰繀椤讳负涓枃銆?6.  **鏈夋晥鎬?*锛氳鍔″繀纭繚杈撳嚭鏄竴涓弗鏍兼湁鏁堢殑JSON鏍煎紡銆傜‘淇濊緭鍑烘彁鍙婄殑id鍧囧湪杈撳叆鐨刬nfo_dict涓紝鏃犳柊澧炪€佹棤淇敼銆?

鐜板湪锛岃澶勭悊浠ヤ笅 info_dict锛?{info_dict}
""".strip()


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="step7/step1: group S4 captions by size and regroup in chunk by LLM")
    parser.add_argument(
        "--input-path",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step6_summary_S3_to_S4\step1_summary\target_total_chars_60000_refine\gpt-5.3-chat-latest",
        help="S4 input path, either a legacy S4_info.json file or a directory of step6 summary json files",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step7_find_related_S4\step1_group",
        help="group output dir",
    )
    parser.add_argument("--chunk-size", type=int, default=30000, help="max chars per group")
    parser.add_argument("--overlap", type=int, default=10000, help="overlap chars between adjacent groups")
    parser.add_argument("--batch-limit", type=int, default=10, help="limit number of output groups")
    parser.add_argument(
        "--selected-models",
        type=str,
        nargs="+",
        default=["gpt-5.3-chat-latest", "gemini-3.1-pro-preview", "claude-sonnet-4-6"],
        help="LLM models to run. Each model will process the same task independently.",
    )
    parser.add_argument("--api-key", type=str, default="", help="LLM API key")
    parser.add_argument("--base-url", type=str, default="https://api.vectorengine.ai/v1", help="LLM API base URL")
    parser.add_argument("--disable-llm-grouping", action="store_true", help="skip LLM regrouping inside each chunk")
    parser.add_argument("--pool-size", type=int, default=12, help="number of worker threads")
    return parser.parse_args()


def parse_s4_index(s4_id: str) -> Tuple[int, Any]:
    raw = str(s4_id or "")
    nums = re.findall(r"\d+", raw)
    if nums:
        return 0, int(nums[-1])
    return 1, raw


def normalize_s4_items(data: Any) -> List[Dict[str, Any]]:
    if not isinstance(data, list):
        raise TypeError("S4_info.json must be a list")

    items: List[Dict[str, Any]] = []
    for item in data:
        if not isinstance(item, dict):
            continue

        s4_id = item.get("S4_id")
        if s4_id is None:
            continue

        s4_caption = item.get("S4_caption", "")
        if s4_caption is None:
            s4_caption = ""
        if not isinstance(s4_caption, str):
            s4_caption = str(s4_caption)

        row = dict(item)
        row["S4_caption"] = s4_caption
        items.append(row)

    items.sort(key=lambda x: parse_s4_index(str(x.get("S4_id", ""))))
    return items


def list_input_json_files(input_dir: str) -> List[str]:
    files: List[str] = []
    for entry in os.scandir(get_long_path(input_dir)):
        if not entry.is_file():
            continue
        if not entry.name.endswith(".json"):
            continue
        if entry.name.endswith("_stats.json"):
            continue
        files.append(entry.path)
    files.sort(key=lambda x: parse_s4_index(os.path.splitext(os.path.basename(x))[0]))
    return files


def normalize_s4_items_from_summary_dir(input_dir: str) -> List[Dict[str, Any]]:
    items: List[Dict[str, Any]] = []
    for json_path in list_input_json_files(input_dir):
        data = load_json(json_path)
        if not isinstance(data, dict):
            continue

        s4_id = os.path.splitext(os.path.basename(json_path))[0]
        s4_caption = data.get("summary_S4", "")
        if s4_caption is None:
            s4_caption = ""
        if not isinstance(s4_caption, str):
            s4_caption = str(s4_caption)

        s3_info = data.get("S3", {})
        if not isinstance(s3_info, dict):
            s3_info = {}

        item = {
            "S4_id": s4_id,
            "S4_caption": s4_caption,
            "from_summary_S3_title": s3_info.get("summary_S3_title", ''),
            "from_summary_S3_caption": s3_info.get("summary_S3_caption", ''),
            "from_S3_keywords": s3_info.get("summary_S3_keywords", {}),
            "source_json_path": json_path,
        }
        items.append(item)

    if not items:
        raise ValueError("no valid step6 summary json files found in input directory")
    return items


def load_input_items(input_path: str) -> List[Dict[str, Any]]:
    if os.path.isdir(get_long_path(input_path)):
        return normalize_s4_items_from_summary_dir(input_path)

    raw_data = load_json(input_path)
    return normalize_s4_items(raw_data)


def resolve_model_input_path(input_path: str, model: str, selected_models: List[str]) -> str:
    normalized_models = [str(x).strip() for x in (selected_models or []) if str(x).strip()]
    candidates: List[str] = []

    for candidate_model in normalized_models:
        suffix = "\\" + candidate_model
        if input_path.endswith(suffix):
            candidates.append(input_path[: -len(suffix)] + "\\" + model)
            break

    candidates.append(os.path.join(input_path, model))
    candidates.append(input_path)

    seen = set()
    for candidate in candidates:
        candidate_abs = os.path.abspath(candidate)
        if candidate_abs in seen:
            continue
        seen.add(candidate_abs)
        if os.path.isdir(get_long_path(candidate)) or os.path.isfile(get_long_path(candidate)):
            return candidate

    raise FileNotFoundError(f"input path not found for model={model}: {input_path}")


def split_by_caption_length(
    items: List[Dict[str, Any]],
    chunk_size: int,
    overlap: int,
) -> List[List[Dict[str, Any]]]:
    if chunk_size <= 0:
        raise ValueError("chunk_size must be > 0")
    if overlap < 0:
        raise ValueError("overlap must be >= 0")

    groups: List[List[Dict[str, Any]]] = []
    current_group: List[Dict[str, Any]] = []
    current_len = 0

    def item_len(x: Dict[str, Any]) -> int:
        return len(str(x.get("S4_caption", "")))

    def calc_overlap_slice(group: List[Dict[str, Any]], max_overlap: int) -> Tuple[List[Dict[str, Any]], int]:
        if max_overlap <= 0 or not group:
            return [], 0
        picked: List[Dict[str, Any]] = []
        total = 0
        for it in reversed(group):
            l = item_len(it)
            if total + l > max_overlap:
                break
            picked.append(it)
            total += l
        picked.reverse()
        return picked, total

    for item in items:
        l = item_len(item)

        if current_group and current_len + l > chunk_size:
            groups.append(current_group)
            overlap_group, overlap_len = calc_overlap_slice(current_group, overlap)
            current_group = overlap_group
            current_len = overlap_len

        current_group.append(item)
        current_len += l

    if current_group:
        groups.append(current_group)

    return groups


def extract_json_payload(text: str) -> str:
    cleaned = (text or "").strip().replace("```json", "```").replace("```JSON", "```")
    cleaned = cleaned.replace("```", "").strip()
    start = cleaned.find("[")
    end = cleaned.rfind("]")
    if start != -1 and end != -1 and end >= start:
        return cleaned[start : end + 1]
    start = cleaned.find("{")
    end = cleaned.rfind("}")
    if start != -1 and end != -1 and end >= start:
        return cleaned[start : end + 1]
    return cleaned


def parse_llm_output(text: str) -> Any:
    payload = extract_json_payload(text)
    try:
        return json.loads(payload)
    except Exception:
        return payload


def normalize_key_objects(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        value = value.strip()
        return [value] if value else []
    return [value]


def map_s4_for_prompt(group_items: List[Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    info_dict: Dict[str, Dict[str, Any]] = {}
    for item in group_items:
        s4_id = str(item.get("S4_id", "")).strip()
        if not s4_id:
            continue
        from_s3_keywords = item.get("from_S3_keywords", {})
        if not isinstance(from_s3_keywords, dict):
            from_s3_keywords = {}
        implicit_info = from_s3_keywords.get("implicit_info", "")
        key_objects = normalize_key_objects(from_s3_keywords.get("key_objects", []))

        info_dict[s4_id] = {
            "caption": str(item.get("S4_caption", "")),
            # "implicit_info": implicit_info,
            # "key_objects": key_objects,
        }
    return info_dict


def get_prompt(info_dict: Dict[str, Dict[str, Any]]) -> str:
    return PROMPT_TEMPLATE.format(info_dict=info_dict)


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("missing API key, please pass --api-key")
    return OpenAI(api_key=api_key, base_url=base_url)


def decorate_relations(parsed_output: Any, group_items: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    if not isinstance(parsed_output, list):
        return []

    raw_map: Dict[str, Dict[str, Any]] = {}
    for item in group_items:
        sid = str(item.get("S4_id", "")).strip()
        if sid:
            raw_map[sid] = item

    decorated: List[Dict[str, Any]] = []
    for item in parsed_output:
        if not isinstance(item, dict):
            continue

        raw_ids = item.get("caption_id", [])
        if not isinstance(raw_ids, list):
            raw_ids = [raw_ids]

        normalized_ids: List[str] = []
        from_caption: Dict[str, Any] = {}
        from_keywords: Dict[str, Any] = {}
        from_S3_title: Dict[str, Any] = {}
        from_S3_caption: Dict[str, Any] = {}

        for rid in raw_ids:
            sid = str(rid).strip()
            if not sid or sid not in raw_map:
                continue
            normalized_ids.append(sid)
            from_caption[sid] = raw_map[sid].get("S4_caption", "")
            from_keywords[sid] = raw_map[sid].get("from_S3_keywords", {})
            from_S3_title[sid] = raw_map[sid].get("from_summary_S3_title", "")
            from_S3_caption[sid] = raw_map[sid].get("from_summary_S3_caption", "")

        normalized_ids = sorted(set(normalized_ids), key=parse_s4_index)
        if not normalized_ids:
            continue

        decorated.append(
            {
                "related_S4_id_list": normalized_ids,
                "len_related_S4_id_list": len(normalized_ids),
                "title(tmp)": item.get("title", ""),
                "summary_S5_caption(tmp)": item.get("summary_brief", ""),
                "from_S4_caption": from_caption,
                "from_S4_keywords": from_keywords,
                "from_S3_title": from_S3_title,
                "from_S3_caption": from_S3_caption,
            }
        )
    return decorated


def process_group(task: Tuple[Any, ...], client: Optional[OpenAI]) -> Dict[str, Any]:
    group_index, group_items, args_dict, save_path = task

    if os.path.exists(get_long_path(save_path)):
        return load_json(save_path)

    prompt_input = map_s4_for_prompt(group_items)
    prompt = ""
    raw_output: Optional[str] = None
    parsed_output: Any = []
    relation_output: List[Dict[str, Any]] = []
    llm_error: Optional[str] = None

    if not args_dict["disable_llm_grouping"]:
        prompt = get_prompt(prompt_input)
        try:
            raw_output = call_llm(client, args_dict["model"], prompt)
            parsed_output = parse_llm_output(raw_output)
            relation_output = decorate_relations(parsed_output, group_items)
        except Exception as exc:
            llm_error = str(exc)
            parsed_output = raw_output if raw_output is not None else ""

    out = {
        "related_S4_id_list": parsed_output,
        "S4_relation": relation_output,
        "group_index": group_index,
        "group_size": len(group_items),
        "group_total_caption_len": sum(len(str(x.get("S4_caption", ""))) for x in group_items),
        "S4_id_list": [x.get("S4_id") for x in group_items],
        "S4_info_list": group_items,
        "step7_step1_group_info": {
            "input_path": args_dict["input_path"],
            "chunk_size": args_dict["chunk_size"],
            "overlap": args_dict["overlap"],
        },
        "step7_step1_llm_group_info": {
            "enable_llm_grouping": not args_dict["disable_llm_grouping"],
            "model": args_dict["model"],
            "prompt_input": prompt_input,
            "prompt": prompt,
            "group_index": group_index,
            "batch_S4_ids": [x.get("S4_id") for x in group_items],
            "batch_S4_info": copy.deepcopy(group_items),
        },
        "raw_model_output": raw_output,
        "error": llm_error,
    }
    dump_json(save_path, out)
    return out


def main() -> None:
    args = parse_args()
    client: Optional[OpenAI] = None
    if not args.disable_llm_grouping:
        client = init_openai_client(args.api_key, args.base_url)

    selected_models = [str(x).strip() for x in (args.selected_models or []) if str(x).strip()]
    if not selected_models:
        raise ValueError("selected_models is empty")

    for model in selected_models:
        model_input_path = resolve_model_input_path(args.input_path, model, selected_models)
        items = load_input_items(model_input_path)
        if not items:
            raise ValueError(f"no valid S4 items found in input for model={model}")

        groups = split_by_caption_length(items, chunk_size=args.chunk_size, overlap=args.overlap)
        if args.batch_limit is not None:
            groups = groups[: args.batch_limit]

        out_dir = os.path.join(
            args.save_dir,
            f"chunk_size_{args.chunk_size}_overlap_{args.overlap}",
            model,
        )
        out_dir = get_long_path(out_dir)
        os.makedirs(out_dir, exist_ok=True)

        args_dict = {
            "input_path": model_input_path,
            "chunk_size": args.chunk_size,
            "overlap": args.overlap,
            "model": model,
            "disable_llm_grouping": args.disable_llm_grouping,
        }

        tasks: List[Tuple[Any, ...]] = []
        outputs: List[Dict[str, Any]] = []
        for idx, group_items in enumerate(groups):
            save_path = os.path.join(out_dir, f"group_{idx}.json")
            if os.path.exists(save_path):
                outputs.append(load_json(save_path))
                continue
            tasks.append((idx, group_items, args_dict, save_path))

        if tasks:
            print(f"model={model} len(tasks)={len(tasks)}")
            worker = partial(process_group, client=client)
            with Pool(args.pool_size) as pool:
                outputs.extend(pool.map(worker, tasks))

        outputs = sorted(outputs, key=lambda x: x.get("group_index", 10**9))

        print(f"done. model={model} total_S4={len(items)} total_groups={len(groups)} finished_groups={len(outputs)}")
        print(f"save_dir={out_dir}")


if __name__ == "__main__":
    main()
