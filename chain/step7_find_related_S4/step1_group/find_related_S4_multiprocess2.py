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
PROMPT_TEMPLATE = """
鎴戝皢涓轰綘鎻愪緵涓€涓弿杩拌棰戝唴瀹圭殑瀛楀吀 `info_dict`銆?# 杈撳叆鏁版嵁鏍煎紡
- `info_dict` 鐨勬牸寮忎负 `{{idx: id_info}}`銆?- `idx` 鏄?*鐗囨鐨勫敮涓€瀛楃涓叉爣璇?*锛屾墍鏈夌墖娈垫寜鏃堕棿椤哄簭鎺掑垪锛?*idx涓哄瓧绗︿覆绫诲瀷锛岀粷闈炴暟瀛楋紝绂佹杞崲涓烘暟瀛椼€佺姝㈢缉鍐欍€佺姝㈢紪閫?*銆?- `id_info` 涓寘鍚瓧娈碉細`caption`锛堢墖娈电洿瑙傛弿杩帮級銆乣implicit_info`锛堥殣鍚俊鎭級銆?
# 鏍稿績浠诲姟
浣犵殑浠诲姟鏄細
1.  娣卞叆鍒嗘瀽鏁翠釜 `info_dict`锛屾⒊鐞嗘墍鏈夌墖娈电殑鏃堕棿绾夸笌鏄鹃殣閫昏緫鍏宠仈銆俢aption鍙ユ湯鐨刐]涓殑鏁板瓧琛ㄧず鏃堕棿鎴筹紝浠呯敤浜庤緟鍔╃悊瑙ｅ厛鍚庨『搴忥紝涓嶄綔涓哄垎绫讳緷鎹€?2.  灏嗘墍鏈夌墖娈碉紙`idx`锛夊垎缁勬垚涓嶅悓鐨?*鐙珛閫昏緫绾跨储/鍙欎簨涓婚**锛屼弗鏍奸伒瀹堜互涓嬬‖鎬ц姹傦細
    - **涓婚蹇呴』鍏蜂綋銆佸叿璞″彲钀藉湴**銆備弗绂佷娇鐢ㄥ娉涜瘝锛堝鈥滄椂浠ｅ彉杩佲€濃€滀汉鐗╂垚闀库€濃€滄儏鎰熺籂钁涒€濓級銆?    - **寮哄埗瑕嗙洊澶氱淮绾跨储绫诲瀷**锛堝彧瑕佽緭鍏ユ暟鎹瓨鍦ㄧ浉鍏崇棔杩癸紝蹇呴』鐙珛鎴愮粍锛屼笉鍙悎骞跺埌鍔ㄤ綔浜嬩欢閲岋級锛?      鈶?**鍏蜂綋琛屼负浜嬩欢閾?*锛堝鈥淎鍜孊鍥犱拱鑿滀环鏍煎彂鐢熶簤鎵у苟鎶ヨ鈥濓級锛?      鈶?**浜虹墿鍏崇郴/鎬佸害婕斿彉閾?*锛堝鈥滃鍐槬鍒濊瀹夐櫟瀹规椂瑷€璇交钄戯紝鍚庡洜鑷韩璺嬫増琚崕濡冨綋浼楄矗缃氾紝鍦颁綅涓庡績鎬佸交搴曢€嗚浆鈥濓級锛?      鈶?**鏍稿績鐗╀欢/淇℃伅娴佽浆閾?*锛堝鈥滀竴灏佸瘑淇＄粡A鎵嬩紶鑷矪锛孊钘忓尶浜庢棫鍖ｄ腑锛屾渶缁堣C鍙戠幇鈥濓級锛?      鈶?**浜虹墿鐘舵€?鏉冨姏杞ㄨ抗閾?*锛堝鈥滀富瑙掍粠鏃佽鎬嚘锛岀粡鍘嗕袱娆℃尗璐ュ悗涓诲姩鎻借矗锛屾渶缁堣幏寰楄瘽璇潈鈥濓級銆?    - **闅愭€у叧鑱斾紭鍏堟彁鍙?*锛氬嵆浣跨墖娈靛湪鏃堕棿涓婁笉杩炵画銆佽〃闈㈣涓烘棤浜ら泦锛屽彧瑕佸瓨鍦ㄦ€佸害瀵规瘮銆佸湴浣嶅崌闄嶃€佹儏鎰熶翰鐤忓彉鍖栥€佺墿鍝佷紡绗斿懠搴旀垨鍥犳灉鍙嶈浆锛?*蹇呴』**鍗曠嫭鎻愮偧涓轰竴鏉＄嫭绔嬩富棰樸€?    - **绾补鎬у師鍒?*锛氭瀯鎴愭煇鏉＄嚎绱㈢殑鎵€鏈夌墖娈靛繀椤?00%鏈嶅姟浜庤涓婚銆傛棤鍏炽€佸急鍏宠仈鐗囨鍧氬喅鍓旈櫎锛涘悓涓€涓婚涓嬬殑鎵€鏈夌浉鍏崇墖娈靛繀椤诲叏閮ㄧ撼鍏ワ紝涓嶅緱閬楁紡銆?    - 涓€涓墖娈靛彲鍚屾椂褰掑睘澶氭潯涓嶅悓缁村害鐨勭嚎绱㈠垎缁勶紱涓€鏉＄嚎绱㈠彲鍖呭惈鏃堕棿涓嶈繛缁殑鐗囨銆?    - 涓婚鍙互鍦ㄦ湁绾跨储涓茶仈銆佷簰鐩告湁浜ら泦鐨勬儏鍐典笅锛屽寘鍚涓牳蹇冧簨浠讹紝渚嬪锛氣€淎鍜孊鍦ㄨ繍鍔ㄤ細涓婄浉璇嗭紝鍚庝竴璧峰姞鍏ョぞ鍥㈡垚涓哄ソ鍙嬶紝鏈€缁堝緱鍒板啝鍐涒€濓紝娉ㄦ剰杩欏嚑涓簨浠跺潎鍜孉銆丅涓や汉鐩稿叧锛屽鏋滄槸涓€浜涙棤鍏崇殑鏍稿績浜嬫儏锛屼緥濡傦細鈥淎鍜孊鍦ㄨ繍鍔ㄤ細涓婄浉璇嗭紝C鍜孊涓€璧锋墦绡悆鈥濓紝杩欎袱涓富棰樻病鏈変换浣曞叧绯伙紝蹇呴』鍒嗗紑缃楀垪鎴愪袱涓富棰樺拰涓や釜鍒嗙粍銆?    - 鍦ㄦ弧瓒充簨浠剁浉鍏虫€х殑鍩虹涓婏紝涓€涓富棰樺泭鎷槸浜嬩欢閾惧簲璇ュ敖鍙兘闀匡紝浜嬩欢灏藉彲鑳藉畬鏁达紝渚嬪杈撳叆涓氦浠ｄ簡鏌愪釜涓婚鐩稿叧鐨?浠朵簨鎯咃紝鍒欎笉瑕佸彧缃楀垪涓や欢銆傚鏋滀袱涓富棰樹箣闂存湁浜ら泦锛屽垯杩欎袱涓富棰樺彲浠ヨ繘涓€姝ュ悎骞躲€?3.  鍑嗙‘鍒楀嚭鏋勬垚姣忔潯绾跨储鐨勬墍鏈夌墖娈垫爣璇嗐€?4.  涓烘瘡鏉＄嚎绱㈡挵鍐欐€荤粨 (`summary_brief`)锛氬瓧鏁扳増50脳璇ョ嚎绱㈢殑鐗囨鏁般€?*閲嶇偣鎻ず閫昏緫婕斿彉杩囩▼**锛堝叧绯诲浣曞崌娓?鎭跺寲/鍙嶈浆锛熺墿浠跺浣曟祦杞?鏀瑰彉灞€鍔匡紵鐘舵€佸浣曡浆鎶橈紵锛夈€傚繀椤婚€愪竴鐐规槑瀵瑰簲ID鎵胯浇鐨勫叿浣撴儏鑺傛垨闅愬惈淇℃伅锛岃鏄庡叾鍦ㄩ摼鏉′腑鐨勮妭鐐逛綔鐢ㄣ€?5.  **寮哄埗澶氱淮鎸栨帢**锛氳緭鍑轰腑闇€鍚屾椂鍖呭惈鏄炬€т簨浠堕摼涓庨殣鎬у叧绯?鐗╀欢閾撅紝灏藉彲鑳借鐩栨墍鏈夊悎鐞嗕笖鐙珛鐨勫彊浜嬮泦鍚堛€?6.  涓ユ牸蹇界暐鏂囨湰鍙ユ湯鐨勬暟瀛楁爣璇哰0/1/2...]锛?*浠呮牴鎹甶dx鍜屽唴鍦ㄩ€昏緫鍒嗙粍**锛屼弗绂佸皢鏃堕棿鎴充綔涓哄垎绫讳緷鎹€?
# 鍒嗙粍涓庢弿杩板己鍒惰鍒?1.  **涓婚鍏疯薄瑙勫垯**锛氭爣棰樺繀椤绘槸鈥滀富璇?鍔ㄤ綔/鍏崇郴/鐗╀欢+婕斿彉缁撴灉/鐘舵€佲€濈殑瀹屾暣鍙ュ紡锛岀姝㈡娊璞″悕璇嶅爢鐮屻€?2.  **绮惧噯鍖归厤瑙勫垯**锛氬畞缂烘瘚婊ャ€備粎淇濈暀寮哄叧鑱旂墖娈碉紝鍓旈櫎鍑戞暟鍐呭銆?3.  **閫昏緫鑷唇瑙勫垯**锛氬洜鏋滃叧绯汇€佹€佸害杞姌銆佺墿鍝佸姩绾垮繀椤婚棴鐜紝涓嶅厑璁告柇瑁傛垨寮鸿鎷兼帴銆?4.  **ID寮哄埗瑙勫垯**锛氫粎浣跨敤杈撳叆涓湡瀹炲瓨鍦ㄧ殑瀛楃涓瞚dx锛屼弗绂佷慨鏀广€佽浆鎹€佺紪閫犮€佹柊澧炪€?
# 杈撳嚭鏍煎紡瑕佹眰
1.  **鍞竴杈撳嚭**锛氫粎杈撳嚭鏍囧噯JSON鍒楄〃锛屾棤浠讳綍棰濆鏂囧瓧銆佽В閲娿€佸墠鍚庣紑銆?2.  **鍒楄〃鍏冪礌**锛氭瘡涓厓绱犱负瀛楀吀锛屽寘鍚細
    - "title": 涓枃绾跨储涓婚锛堥渶绗﹀悎涓婅堪鍥涚淮瑕佹眰锛夈€?    - "caption_id": 瀛楃涓插垪琛紝涓ユ牸浣跨敤杈撳叆鐨勫師濮媔dx锛岄『搴忔寜閫昏緫鍙戝睍鎺掑垪銆?    - "summary_brief": 绾跨储涓枃鎬荤粨锛岀鍚堝瓧鏁拌姹傦紝鏄庣‘鏍囨敞ID涓庤妭鐐逛綔鐢ㄣ€?3.  **鏍煎紡绀轰緥**锛?    杈撳叆: `{{'test_0': {{'caption': '澶忓啲鏄ョ灔浜嗗畨闄靛涓€鐪硷紝绁炶壊涓嶅睉[1]'}}, 'test_5': {{'caption': '澶忓啲鏄ュ洜椤舵挒鍗庡琚綒璺紝浣庡ご涓嶈[5]'}}}}`
    杈撳嚭: `[{{"title": "澶忓啲鏄ュ垵瑙佹椂杞昏瀹夐櫟瀹癸紝鍚庡洜椤舵挒鍗庡鍙楃綒鑰屾皵鐒版敹鏁?, "caption_id": ["test_0", "test_5"], "summary_brief": "test_0灞曠幇澶忓啲鏄ュ垵鏈熷瀹夐櫟瀹圭殑杞绘參鎬佸害锛宼est_5璁板綍鍏跺洜璺嬫増瑙︽€掑崕濡冭缃氳藩鍚庣殑绁炴€佽浆鍙樸€備袱鐗囨褰㈡垚椴滄槑鎬佸害瀵规瘮锛屽畬鏁村嬀鍕掑嚭澶忓啲鏄ヤ粠鍌叉參鍒板彈鎸敹鏁涚殑鍏崇郴/鍦颁綅婕斿彉杞ㄨ抗"}}]`
4.  杈撳嚭蹇呴』涓哄悎娉旿SON锛屾墍鏈夊唴瀹逛负涓枃锛孖D瀹屽叏鍖归厤杈撳叆銆?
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
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step5_summary_S2_to_S3\step4_process_S4\S4_info.json",
        help="S4_info.json path",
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
    parser.add_argument("--model", type=str, default="gpt-5.3-chat-latest", help="LLM model name")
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

        for rid in raw_ids:
            sid = str(rid).strip()
            if not sid or sid not in raw_map:
                continue
            normalized_ids.append(sid)
            from_caption[sid] = raw_map[sid].get("S4_caption", "")
            from_keywords[sid] = raw_map[sid].get("from_S3_keywords", {})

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

    raw_data = load_json(args.input_path)
    items = normalize_s4_items(raw_data)
    if not items:
        raise ValueError("no valid S4 items found in input")

    groups = split_by_caption_length(items, chunk_size=args.chunk_size, overlap=args.overlap)
    if args.batch_limit is not None:
        groups = groups[: args.batch_limit]

    out_dir = os.path.join(
        args.save_dir,
        f"chunk_size_{args.chunk_size}_overlap_{args.overlap}",
        args.model,
    )
    out_dir = get_long_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    args_dict = {
        "input_path": args.input_path,
        "chunk_size": args.chunk_size,
        "overlap": args.overlap,
        "model": args.model,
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
        worker = partial(process_group, client=client)
        with Pool(args.pool_size) as pool:
            outputs.extend(pool.map(worker, tasks))
        # for task in tasks:
        #     outputs.append(process_group(task, client=client))

    outputs = sorted(outputs, key=lambda x: x.get("group_index", 10**9))

    print(f"done. total_S4={len(items)} total_groups={len(groups)} finished_groups={len(outputs)}")
    print(f"save_dir={out_dir}")


if __name__ == "__main__":
    main()
