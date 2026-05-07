import argparse
import copy
import json
import os
import re
import sys
from functools import partial
from multiprocessing.dummy import Pool
from typing import Any, Dict, List, Optional, Set, Tuple

from openai import OpenAI

papth0 = os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))

from utils import call_llm, get_long_path


PROMPT_TEMPLATE = """
鎴戝皢涓轰綘鎻愪緵涓€涓弿杩拌棰戝唴瀹圭殑瀛楀吀 `info_dict`鍜岀姝㈢敓鎴愮殑涓婚`prevent_titles`銆?# 杈撳叆鏁版嵁鏍煎紡
- `info_dict` 鐨勬牸寮忎负 `{{idx: id_info}}`銆?
- `idx` 鏄?*鐗囨鐨勫敮涓€瀛楃涓叉爣璇?*锛屾墍鏈夌墖娈垫寜鏃堕棿椤哄簭鎺掑垪锛?*idx涓哄瓧绗︿覆绫诲瀷锛岀粷闈炴暟瀛楋紝绂佹杞崲涓烘暟瀛椼€佺姝㈢缉鍐欍€佺姝㈢紪閫?*銆?- `id_info` 涓彲鑳藉寘鍚涓嬪瓧娈碉細
  - `caption`: 璇ョ墖娈电殑鐩磋鎻忚堪銆?  - `implicit_info`: 璇ョ墖娈靛彲鑳介殣鍚殑淇℃伅銆?- `prevent_titles` 鏄竴涓垪琛紝鍖呭惈鎵€鏈夌姝㈢敓鎴愮殑涓婚锛屾瘡涓富棰樻槸涓€涓瓧绗︿覆銆?  
# 鏍稿績浠诲姟
浣犵殑浠诲姟鏄細
1.  娣卞叆鍒嗘瀽鏁翠釜 `info_dict`锛屾⒊鐞嗘墍鏈夎棰戠墖娈电殑鏃堕棿绾夸笌鍐呭湪閫昏緫鍏宠仈銆俢aption鍙ユ湯鐨刐]涓殑鏁板瓧琛ㄧず鏃堕棿锛屾暟瀛楄秺灏忥紝鏃堕棿瓒婃棭銆?2.  灏嗘墍鏈夌墖娈碉紙`idx`锛夋⒊鐞嗗苟鍒掑垎涓哄鏉?*缁煎悎鐨勬晠浜嬬嚎/閫昏緫閾?*銆?*瑕佹眰浜嬩欢閾剧殑鏃堕棿璺ㄥ害灏藉彲鑳藉ぇ锛屽泭鎷敖鍙兘澶氱殑淇℃伅锛屽嵆渚胯繖浜涗俊鎭寘鍚涓富棰樸€傚嵆濡傛灉涓や釜閫昏緫閾句箣闂磋繕瀛樺湪鍏崇郴锛屽垯鍙互杩涗竴姝ュ悎骞躲€?*浣嗘槸绂佹鐢熸垚prevent_titles涓瀹氱殑涓婚銆?* **浣?*蹇呴』浠庝互涓嬬淮搴?*杩涜鎸栨帢鍜屽垎缁勶紝涓ユ牸閬靛畧浠ヤ笅纭€ц姹傦細

    
    
    1锛夊洜鏋滈摼鏉★細浼忕瑪銆佽捣鍥犱笌缁撴灉
    - 鏍稿績瀹氫箟锛?灏嗗湪鎯呰妭涓婂瓨鍦ㄥ墠鍚庨€昏緫鍏宠仈鐨勭墖娈典覆鑱旇捣鏉ワ紝鏋勫缓涓€鏉♀€滃洜涓篈锛屾墍浠锛岃繘鑰屽鑷碈鈥濈殑瀹屾暣浜嬩欢閾俱€?    - 鍏抽敭鐗瑰緛锛?        鏃堕棿椹卞姩锛?鐗囨涔嬮棿閫氬父鏈夋槑纭殑鏃堕棿鍏堝悗椤哄簭銆?        閫昏緫渚濊禆锛?鍚庣画鐗囨鐨勫彂鐢燂紝鏄互鍓嶉潰鐗囨涓哄墠鎻愭垨鐩存帴缁撴灉銆?        鍏宠仈寮哄害锛?鍏崇郴鍙互鏄己鍥犳灉锛堢洿鎺ュ鑷达級锛屼篃鍙互鏄急鍥犳灉锛堝垱閫犱簡鏉′欢/鍙兘鎬э級銆?    - 绀轰緥锛氱墖娈典竴鎻忓啓浜嗕竴灏佷俊鐨勫唴瀹癸紝鐗囨浜屾弿鍐橝鎶婅繖灏佷俊浜ょ粰B锛岀墖娈典笁鎻忓啓B娌℃湁鏀朵俊锛孉寰堜激蹇冦€?    - 绀轰緥锛氱墖娈典竴鎻忓啓A鑰冧笂澶у锛岀墖娈典簩鎻忓啓A鍜孊鍙傚姞绀惧洟锛岀墖娈典笁鎻忓啓A鍦ㄥぇ瀛﹂噷鍜孊鍥犱负鍏磋叮涓€鑷寸粨浜や簡濂藉弸銆傜墖娈典竴鐩告瘮鐗囨浜屼笉鏄壒鍒洿鎺ョ殑鍘熷洜锛屼絾鏄篃灏介噺鎶婅繖涓変釜鐗囨鍒嗘垚涓€缁勩€?    
    2锛変汉鐗╂€ф牸銆佸懡杩愪笌鍏崇郴绾?    - 鎻愬彇浠ョ壒瀹氫汉鐗╃殑鎬ф牸搴曡壊銆佹€ф牸杞彉銆佸懡杩愯捣浼忥紝鎴栦袱浜?澶氫汉鍏崇郴鍙戝睍涓烘牳蹇冪殑涓茶仈绾跨储銆?    -鍏抽敭鐗瑰緛锛?        浜虹墿涓績锛?杩欐潯绾跨储鐨勪富璇案杩滄槸鈥滄煇浜衡€濇垨鈥滄煇鍑犱汉鈥濄€?        鍐呭湪椹卞姩锛?閲嶇偣鍦ㄤ簬灞曠幇浜虹墿鎬ф牸鐨勫叿璞″寲浣撶幇銆佷汉鐗╁唴蹇冪殑鍙樺寲銆佸姩鏈虹殑婕斿彉鎴栧叧绯荤殑鍗囨俯/闄嶆俯銆?        闈炵嚎鎬э細 鍙兘鍖呭惈鍥炲繂銆佸績鐞嗘椿鍔ㄧ瓑锛屼笉瀹屽叏渚濊禆浜庡閮ㄤ簨浠剁殑绾挎€ф帹杩涖€?    - 绀轰緥锛氣€淎鏈€鍒濈湅涓嶈捣B锛屾渶鍚庤棰嗗璐ｇ綒鈥濄€佲€淎涓嶣浠庡垵璇嗚浼氬埌鏈€缁堢粨涓虹敓姝讳箣浜も€濄€佲€淐鍦ㄧ粡鍘嗗娆℃尗鎶樺悗鎬ф牸閫愭笎榛戝寲鐨勮繃绋嬧€濓紝鈥淎澶氭鍜屼汉鍙戠敓鍐茬獊锛屼綋鐜板叾鑷偛鎬ф牸鐨勪簨浠垛€?    
    3锛夋牳蹇冪墿浠?绾跨储娴佽浆绾?    - 鎻愬彇浠ユ煇涓叧閿墿鍝佺殑鍑虹幇銆佷紶閫掋€佷涪澶卞強鍏跺浜虹墿/鎯呰妭浜х敓鐨勮繛閿佸弽搴斾负鏍稿績鐨勪覆鑱旂嚎绱€?    - 绀轰緥锛氣€滀竴灏佸涔﹀湪涓変唬浜轰箣闂寸殑娴佽浆涓庣簿绁炰紶鎵库€濄€佲€滅绉樻棩璁版湰琚彂鐜板悗寮曞彂鐨勪竴绯诲垪瑙ｅ瘑涓庤拷韪€濄€?    
    
    4锛夋綔钘忓姩鏈轰笌闅愮鍏宠仈
    -  鎸栨帢琛ㄩ潰鎯呰妭涔嬩笅闅愯棌鐨勬繁灞傚姩鏈恒€佺瀵嗗叧绯绘垨闀挎湡鍥捐皨锛屽皢鏆楃ず杩欎簺鈥滄殫绾库€濈殑鐗囨鑱旂郴璧锋潵锛屾彮绀烘晠浜嬬殑鍙︿竴灞傞潰銆?    - 绀轰緥锛氣€淎鏃╁勾璋嬪B涓嶆垚锛屽骞村悗鍙堝B鐨勫瀛愪笅鎵嬶紝浣撶幇浜咥闀挎湡鐨勫浠囧績鐞嗏€?    - 绀轰緥锛?        浼忕瑪 (idx 6): 鍦ㄤ竴娆″叕鍙歌仛浼氫笂锛屽钩鏃ュ拰鍠勭殑鍒樺壇鎬绘剰鍛虫繁闀垮湴瀵逛富瑙掕锛氣€滃勾杞讳汉锛屾湁鏃跺€欓€€涓€姝ユ墠鑳界湅寰楁洿杩溿€傗€?        鏄鹃湶 (idx 14): 涓昏鐨勬牳蹇冮」鐩暟鎹娉勯湶锛岃€岀洃鎺ф樉绀哄垬鍓€诲湪浜嬪彂鍓嶆浘杩涘叆杩囨湇鍔″櫒鏈烘埧銆?        鎻 (idx 25): 鍦ㄤ富瑙掕钁ｄ簨浼氶棶璐ｆ椂锛屽垬鍓€绘嬁鍑轰簡鍙︿竴浠藉畬鏁寸殑鏂规锛屽師鏉ヤ粬鏃╁凡瀵熻瀵规墜鍏徃鐨勯棿璋嶈涓猴紝鏁呮剰鐢ㄦ硠闇茬殑鍋囨暟鎹瀵煎鏂癸紝骞跺埄鐢ㄤ富瑙掔殑鍐插姩鎬ф牸瀹屾垚浜嗘暣涓竷灞€銆?    
    5锛夐暅鍍忕粨鏋勶細骞宠銆佸鐓т笌鍙嶈
    - 鏍稿績瀹氫箟锛?鎵惧嚭鍦ㄧ粨鏋勩€佸満鏅€佹儏鎰熸垨涓婚涓婄浉浼兼垨鐩稿弽鐨勭墖娈碉紝灏嗗畠浠苟缃紝浠ュ舰鎴愬己鐑堢殑瀵规瘮銆佸懠搴旀垨鍙嶈鏁堟灉锛屾繁鍖栦富棰樸€?    - 鍏抽敭鐗瑰緛锛?        缁撴瀯鐩镐技鎬э細 涓や釜鎴栧涓墖娈靛彲鑳藉彂鐢熷湪鐩镐技鐨勫湴鐐广€佹椂闂达紙濡傞兘鏄啲澶╋級锛屾垨鍖呭惈鐩镐技鐨勫姩浣?瀵硅瘽銆?        鍐呮兜宸紓鎬э細 灏界澶栭儴缁撴瀯鐩镐技锛屼絾浜虹墿鐨勫績澧冦€佸叧绯汇€佸澧冨嵈鍙戠敓浜嗗法澶у彉鍖栵紝浠庤€屼骇鐢熸垙鍓у紶鍔涖€?    - 绀轰緥鈥滅涓€骞寸殑鍐ぉ鍜岀涓夊勾鐨勫啲澶╅兘寰堝瘨鍐凤紝绗竴骞村ぇ瀹堕綈鑱氫竴鍫傦紝绗笁骞村嵈娌″嚑涓汉鍥炲銆傗€?    
    6锛夌浉杩戣〃杩扮墖娈?    - 杈撳叆鏉愭枡涓彲鑳藉瓨鍦ㄥ涓唴瀹规暣浣撹涔夊樊涓嶅锛屽彧鏈夌粏寰尯鍒紝灏嗕粬浠悎骞朵负涓€缁勩€傛敞鎰忥紝杩欎釜鍒嗙粍鍙互鍜屽叾浠栧垎缁勫悎骞躲€?    - 绀轰緥锛氳緭鍏ヤ腑鍖呮嫭 0:鈥淎鍜孊涓€璧峰紑杞﹀幓鍟嗗満鈥濓紝1:鈥淏寮€杞﹀甫A鍘诲晢鍦鸿喘鐗┾€濓紝2:鈥淎鍜孊鍦ㄥ晢鍦轰拱浜嗕笢瑗库€濓紝鍓嶄袱涓墖娈垫剰鎬濆樊涓嶅锛岃繖涓変釜鐗囨搴旇閮芥斁鍦ㄤ竴缁勶紝鑰屼笉鏄痆0,2]鍜孾1,2]

    **鏁呬簨绾跨‖鎬х害鏉?*锛?    - **涓ョ浣跨敤瀹芥硾涓婚**锛堝鏃朵唬宸ㄥ彉銆佸搴敓娲汇€佺ぞ浼氬彉杩佺瓑锛夛紝涓婚蹇呴』鍍忎笂杩扮ず渚嬩竴鏍峰叿浣撱€佹湁鏄庣‘鐨勪富浣撳拰璧板悜銆?    - 鏁呬簨绾块摼鏉″簲灏藉彲鑳介暱涓斿畬鏁淬€備緥濡傦紝鍏充簬鈥滃鍐槬鈥濈殑鏁呬簨绾匡紝蹇呴』鎶婂ス娆鸿礋浜恒€佽鍛婂彂銆佽璐ｇ綒鐨勬墍鏈夌浉鍏崇墖娈靛叏閮ㄦ敹褰曪紝涓嶈兘鍙綏鍒椾竴鍗娿€傚鏋滀袱鏉＄嚎鏈夋繁搴︿氦闆嗭紝鍙互鍚堝苟涓轰竴涓洿瀹屾暣鐨勪富棰樸€?    - 涓€涓墖娈靛彲褰掑睘澶氫釜涓嶅悓鐨勬晠浜嬬嚎锛堜緥濡傛煇鐗囨鏃㈠睘浜庣墿浠剁嚎锛屼篃灞炰簬浜虹墿鍏崇郴绾匡級锛屼竴鏉℃晠浜嬬嚎鍙寘鍚笉杩炵画鐨勭墖娈点€?
3.  鍑嗙‘鍒楀嚭鏋勬垚姣忔潯鏁呬簨绾跨殑鎵€鏈夌墖娈垫爣璇嗐€?4.  涓烘瘡鏉℃晠浜嬬嚎鎾板啓鎬荤粨 (`summary_brief`)锛氬瓧鏁扳増50脳璇ュ垎缁勭殑鐗囨鏁帮紝閲嶇偣浜や唬鍓ф儏鑴夌粶锛岃鐩栨墍鏈夋牳蹇冩儏鑺?缁嗚妭+闅愬惈淇℃伅锛?*蹇呴』鏍囨敞瀵瑰簲鐗囨ID锛堝ID:xxx锛?*锛岃鍦ㄦ€荤粨涓槑纭偣鍑哄摢涓墖娈礽d瀵瑰簲鍝釜淇℃伅銆?5.  纭繚杈撳叆鐨勬瘡涓€涓猧dx閮借鍒嗛厤缁欒嚦灏戜竴鏉℃晠浜嬬嚎锛屽鏋滄病鏈夊悎閫傜殑绾匡紝蹇呴』鍗曠嫭鎴愪竴鏉°€?6.  姣忎釜闆嗗悎搴斿綋**灏介噺瀹屾暣**锛屼緥濡傦細杈撳叆涓猴細{{a0:A蹇冩儏涓嶅ソ, a1:A鍦ㄨ彍甯傚満涔拌彍, a2:A鍜岃彍甯傚満鎽婁富鍚垫灦, a3:B鍦ㄥ叕鍙镐笂鐝瓆}锛屽垯[a0,a1,a2]搴斿綋鍒嗕负涓€缁勶紝鍥犱负a0鏆楃ず浜咥鍜屾憡涓诲惖鏋剁殑闂存帴鍘熷洜銆傝浠旂粏鍒嗘瀽涓嶅悓浜嬩欢鐨勫叧鑱旓紝鎵惧嚭瀹屾暣鐨勯€昏緫閾俱€?7. 娉ㄦ剰锛岃緭鍏info_dict` 鐨勬牸寮忎负 `{{idx: id_info}}`銆?id_info鍖呭惈caption鍜宨mplicit_info銆傝繖浜涙枃鏈殑鍙ユ湯涓彲鑳芥湁鏁板瓧鏍囪瘑[0,1]銆傝繖浜涙暟瀛椾唬琛ㄤ簨浠跺彂鐢熺殑鏃堕棿锛屾暟瀛楄秺灏忔椂闂磋秺鏃┿€傝**鍔″繀涓嶈**鎶婅繖浜涙爣璇嗗綋鍋氬垎绫荤殑鍙傝€冧緷鎹紝璇?*鍔″繀涓嶈**鎶婅繖浜涙爣璇嗗綋鍋氬垎绫荤殑鍙傝€冧緷鎹紝鍙牴鎹甶dx杩涜鍒嗙被锛屽彧鏍规嵁idx杩涜鍒嗙被锛?
# 鍒嗙粍涓庢弿杩板己鍒惰鍒?0.  **鍒╃敤鎵€鏈夌粨鏋勫寲淇℃伅**锛氫綘蹇呴』缁煎悎鍒╃敤 `id_info` 瀛楀吀涓殑鎵€鏈変俊鎭€俙caption` 鎻忚堪浜嗗熀鏈涓猴紝鑰?`implicit_info`, 鎻愪緵浜嗙悊瑙ｄ簨浠舵繁灞傞€昏緫鐨勫叧閿嚎绱€?1.  **涓婚鍛藉悕瑙勫垯**锛氫富棰樺繀椤诲寘鍚叿浣撶殑浜虹墿/鐗╀欢/琛屼负璧板悜锛岀姝㈠娉涚缁熴€?2.  **鐗囨鍖归厤瑙勫垯**锛氫粎淇濈暀璐村悎褰撳墠鏁呬簨绾夸富棰樼殑鐗囨锛屾棤鍏崇墖娈靛繀椤诲墧闄ゃ€?3.  **浜嬩欢鏋勬垚鐨勭伒娲绘€?*锛?    *   **涓€涓簨浠跺彲浠ョ敱澶氫釜搴忓彿涓嶈繛缁殑鐗囨鏋勬垚銆?*
    *   **涓€涓墖娈典篃鍙互琚鐢ㄤ簬鎻忚堪澶氫釜涓嶅悓鐨勪簨浠躲€?*
4.  **ID寮哄埗鏍￠獙瑙勫垯**锛?    *   浠呬娇鐢╜info_dict`涓?*鐪熷疄瀛樺湪鐨勫瓧绗︿覆idx**锛屼弗绂佺敓鎴愪换浣曡緭鍏ヤ腑娌℃湁鐨勬爣璇嗐€?    *   绂佹灏嗗瓧绗︿覆idx杞崲涓烘暟瀛椼€佺畝鍐欍€佹浛鎹㈠瓧绗︼紝蹇呴』瀹屽叏鍘熸牱澶嶅埗銆?
# 杈撳嚭鏍煎紡瑕佹眰锛坄idx`锛夛紝**蹇呴』涓ユ牸鍘熸牱浣跨敤杈撳叆涓殑瀛楃涓瞚dx锛屼笉寰椾慨鏀广€佽浆鏁板瓧銆佺畝鍐欍€佹柊澧?*銆?1.  **鍞竴杈撳嚭**锛氭渶缁堢殑杈撳嚭蹇呴』鏄竴涓狫SON鏍煎紡鐨勫垪琛?list)銆?2.  **鍒楄〃鍏冪礌**锛氬垪琛ㄤ腑鐨勬瘡涓厓绱犻兘鏄竴涓瓧鍏?dict)锛岃瀛楀吀蹇呴』鍖呭惈浠ヤ笅閿細
    -   `"caption_id"`: (list of strings) 缁勬垚璇ヤ簨浠剁殑鎵€鏈夌墖娈电殑**瀛楃涓叉爣璇嗗垪琛?*锛屼弗鏍煎師鏍蜂娇鐢ㄨ緭鍏dx銆?    -   `"title"`: (string) 璇ヤ簨浠剁殑涓枃涓婚銆傚ぇ绾?0瀛楋紝绠€瑕佷氦浠ｆ牳蹇冧簨浠讹紝濡傛湁蹇呰锛屽彲浠ヤ氦浠ｆ牳蹇冮殣鍚俊鎭€?    -   `"summary_brief"`: (string) 瀵硅浜嬩欢鐨勭畝鐭€荤粨銆傚湪鎬荤粨鏃舵爣娉ㄤ俊鎭嚭澶勶紝鍗充粠鍝釜鐗囨id涓緱鍒拌淇℃伅銆?3.  **鏍煎紡绀轰緥**锛?    -   杈撳叆: `{{'test_0': {{'caption': 'A鍜孊涓婁簡涓€杈嗚豹鍗庤娇杞0]'}}, 'test_1': {{'caption': 'A鍜孊寮€杞﹀墠寰€鍏洯[2]'}}}}`
    -   杈撳嚭: `[{{"caption_id": ["test_0", "test_1"], "title":"AB涔樿溅鍘诲叕鍥?,"summary_brief": "A鍜孊涓€鍚屼箻杞?test_0涓殑[0]锛夛紝寮€杞﹀墠寰€鍏洯锛坱est_1涓殑[2]锛?,}}]`
4.  **涓ユ牸鎬?*锛氶櫎浜嗚繖涓狫SON鏍煎紡鐨勫垪琛ㄥ锛岀粷瀵逛笉瑕佽緭鍑轰换浣曞叾浠栬В閲娿€佽鏄庛€佷粙缁嶆垨浠讳綍鏃犲叧鏂囧瓧銆?5.  **璇█**锛氭墍鏈夎緭鍑哄唴瀹瑰繀椤讳负涓枃銆?6.  **鏈夋晥鎬?*锛氳鍔″繀纭繚杈撳嚭鏄竴涓弗鏍兼湁鏁堢殑JSON鏍煎紡銆傜‘淇濊緭鍑烘彁鍙婄殑id鍧囧湪杈撳叆鐨刬nfo_dict涓紝鏃犳柊澧炪€佹棤淇敼銆?
鐜板湪锛岃澶勭悊浠ヤ笅鍐呭
`prevent_title`:
{previous_title}
info_dict锛?{info_dict}
""".strip() 



def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


def normalize_id(value: Any) -> str:
    return str(value or "").strip()


def numeric_sort_key(value: Any) -> Tuple[int, Any]:
    raw = normalize_id(value)
    nums = re.findall(r"\d+", raw)
    if nums:
        return 0, int(nums[-1])
    return 1, raw


def ensure_str_list(values: Any) -> List[str]:
    if isinstance(values, list):
        out = [normalize_id(x) for x in values]
        return [x for x in out if x]
    if values is None:
        return []
    value = normalize_id(values)
    return [value] if value else []


def deduplicate_preserve_order(items: List[str]) -> List[str]:
    seen: Set[str] = set()
    out: List[str] = []
    for item in items:
        if item in seen:
            continue
        seen.add(item)
        out.append(item)
    return out


def extract_json_payload(text: str) -> str:
    cleaned = (text or "").strip()
    if "</think>" in cleaned:
        cleaned = cleaned.split("</think>")[-1].strip()
    cleaned = cleaned.replace("```json", "```").replace("```JSON", "```")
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


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("missing API key")
    return OpenAI(api_key=api_key, base_url=base_url)


def load_related_s4_groups(path: str) -> List[Dict[str, Any]]:
    raw = load_json(path)
    if not isinstance(raw, list):
        raise TypeError(f"merged_related_S4_info must be list: {path}")

    groups: List[Dict[str, Any]] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        related_s4_ids = sorted(set(ensure_str_list(item.get("related_S4_id_list", []))), key=numeric_sort_key)
        groups.append(
            {
                "group_index": idx,
                "related_S4_id_list": related_s4_ids,
                "source_related_S4_group_info": copy.deepcopy(item),
            }
        )
    return groups


def load_s4_to_l2_map(path: str) -> Dict[str, List[str]]:
    raw = load_json(path)
    if not isinstance(raw, dict):
        raise TypeError(f"s4->l2 json must be dict: {path}")
    mapping = raw.get("all_related_S4_to_l2", {})
    if not isinstance(mapping, dict):
        raise TypeError("all_related_S4_to_l2 must be dict")

    out: Dict[str, List[str]] = {}
    for s4_id, l2_ids in mapping.items():
        key = normalize_id(s4_id)
        if not key:
            continue
        out[key] = sorted(set(ensure_str_list(l2_ids)), key=numeric_sort_key)
    return out


def load_l2_idx_to_l3_id_map(path: str) -> Dict[str, str]:
    raw = load_json(path)
    if not isinstance(raw, dict):
        raise TypeError(f"l2->l3 json must be dict: {path}")

    mapping = raw.get("l2_idx_to_l3_id", {})
    if not isinstance(mapping, dict):
        raise TypeError("l2_idx_to_l3_id must be dict")

    out: Dict[str, str] = {}
    for l2_idx, l3_id in mapping.items():
        k = normalize_id(l2_idx)
        v = normalize_id(l3_id)
        if not k or not v:
            continue
        out[k] = v.replace("__", "_")
    return out


def load_l3_order(path: str) -> Dict[str, int]:
    raw = load_json(path)
    if not isinstance(raw, list):
        raise TypeError(f"l3 idx list must be list: {path}")
    rank: Dict[str, int] = {}
    for idx, l3_id in enumerate(raw):
        key = normalize_id(l3_id)
        if key:
            rank[key] = idx
    return rank


def load_l3_caption_map(path: str) -> Dict[str, str]:
    raw = load_json(path)
    if not isinstance(raw, dict):
        raise TypeError(f"l3 detail must be dict: {path}")
    out: Dict[str, str] = {}
    for k, v in raw.items():
        key = normalize_id(k)
        if key:
            out[key] = str(v or "")
    return out


def sort_l3_ids(ids: List[str], l3_rank: Dict[str, int]) -> List[str]:
    return sorted(
        ids,
        key=lambda x: (0, l3_rank[x]) if x in l3_rank else (1, numeric_sort_key(x)),
    )


def build_l3_batch_info(
    related_s4_ids: List[str],
    s4_to_l2_map: Dict[str, List[str]],
    l2_idx_to_l3_id: Dict[str, str],
    l3_rank: Dict[str, int],
    l3_caption_map: Dict[str, str],
) -> Tuple[Dict[str, Dict[str, str]], Dict[str, Any]]:
    merged_l2_ids: List[str] = []
    missing_s4_ids: List[str] = []
    missing_l2_to_l3: List[str] = []
    missing_l3_caption: List[str] = []

    for s4_id in related_s4_ids:
        l2_ids = s4_to_l2_map.get(s4_id, [])
        if not l2_ids:
            missing_s4_ids.append(s4_id)
            continue
        merged_l2_ids.extend(l2_ids)
    merged_l2_ids = sorted(set(merged_l2_ids), key=numeric_sort_key)

    merged_l3_ids: List[str] = []
    for l2_id in merged_l2_ids:
        l3_id = l2_idx_to_l3_id.get(l2_id)
        if not l3_id:
            missing_l2_to_l3.append(l2_id)
            continue
        merged_l3_ids.append(l3_id)
    merged_l3_ids = deduplicate_preserve_order(merged_l3_ids)
    merged_l3_ids = sort_l3_ids(merged_l3_ids, l3_rank)

    batch_info: Dict[str, Dict[str, str]] = {}
    for l3_id in merged_l3_ids:
        caption = l3_caption_map.get(l3_id, "")
        if not caption:
            missing_l3_caption.append(l3_id)
        batch_info[l3_id] = {"caption": caption, "implicit_info": ""}

    detail = {
        "missing_related_S4_id_list": sorted(set(missing_s4_ids), key=numeric_sort_key),
        "missing_l2_to_l3_id_list": sorted(set(missing_l2_to_l3), key=numeric_sort_key),
        "missing_l3_caption_id_list": sorted(set(missing_l3_caption), key=numeric_sort_key),
        "possible_related_l2_id_list": merged_l2_ids,
        "possible_related_l3_id_list": merged_l3_ids,
    }
    return batch_info, detail


def load_group_brief_title_map(brief_title_dir: str) -> Dict[int, Dict[str, Any]]:
    pattern = os.path.join(get_long_path(brief_title_dir), "group_*.json")
    out: Dict[int, Dict[str, Any]] = {}
    for path in sorted(glob_glob(pattern), key=numeric_sort_key):
        item = load_json(path)
        if not isinstance(item, dict):
            continue
        group_index = item.get("group_index")
        if not isinstance(group_index, int):
            try:
                group_index = int(group_index)
            except Exception:
                continue
        out[group_index] = item
    return out


def glob_glob(pattern: str) -> List[str]:
    import glob

    return glob.glob(pattern)


def build_previous_titles_from_brief_group(
    group_index: int,
    possible_related_l2_id_list: List[str],
    brief_title_group_map: Dict[int, Dict[str, Any]],
) -> Tuple[List[str], Dict[str, Any]]:
    group_result = brief_title_group_map.get(group_index, {})
    merged_previous_title_list = group_result.get("merged_previous_title_list", [])
    if not isinstance(merged_previous_title_list, list):
        merged_previous_title_list = []

    previous_titles: List[str] = []
    title_items: List[Dict[str, Any]] = []
    for idx, item in enumerate(merged_previous_title_list, start=1):
        if not isinstance(item, dict):
            continue
        merged_title = str(item.get("merged_title", "")).strip()
        if not merged_title:
            continue
        from_l2_id_list = ensure_str_list(item.get("from_l2_id_list", []))
        title_items.append(
            {
                "title_id": idx,
                "title": merged_title,
                "from_l2_id_list": from_l2_id_list,
                "source_merged_title_info": copy.deepcopy(item),
            }
        )
        previous_titles.append(merged_title)

    previous_titles = deduplicate_preserve_order(previous_titles)
    return previous_titles, {
        "previous_title_items": title_items,
        "brief_title_group_found": group_index in brief_title_group_map,
        "possible_related_l2_id_list": possible_related_l2_id_list,
        "merged_previous_title_count": len(title_items),
    }


def get_prompt(info_dict: Dict[str, Dict[str, str]], previous_title: List[str]) -> str:
    return PROMPT_TEMPLATE.format(info_dict=info_dict, previous_title=previous_title)


def decorate_relations(
    parsed_output: Any,
    batch_info: Dict[str, Dict[str, str]],
) -> List[Dict[str, Any]]:
    if not isinstance(parsed_output, list):
        return []

    decorated: List[Dict[str, Any]] = []
    for item in parsed_output:
        if not isinstance(item, dict):
            continue

        raw_ids = item.get("caption_id", [])
        if not isinstance(raw_ids, list):
            raw_ids = [raw_ids]

        normalized_ids: List[str] = []
        from_l3_caption: Dict[str, str] = {}
        for rid in raw_ids:
            l3_id = normalize_id(rid)
            if not l3_id or l3_id not in batch_info:
                continue
            normalized_ids.append(l3_id)
            from_l3_caption[l3_id] = batch_info[l3_id].get("caption", "")

        normalized_ids = deduplicate_preserve_order(normalized_ids)
        if not normalized_ids:
            continue

        decorated.append(
            {
                "related_l3_id_list": normalized_ids,
                "len_related_l3_id_list": len(normalized_ids),
                "summary_S1_title(tmp)": item.get("title", ""),
                "summary_S1_caption(tmp)": item.get("summary_brief", ""),
                "from_l3_caption": from_l3_caption,
            }
        )
    return decorated


def process_group(task: Tuple[Any, ...], client: Optional[OpenAI]) -> Dict[str, Any]:
    group_info, batch_info, group_detail, previous_title, previous_title_meta, args_dict, save_path = task

    if os.path.exists(get_long_path(save_path)):
        return load_json(save_path)

    prompt = ""
    raw_output: Optional[str] = None
    parsed_output: Any = []
    relation_output: List[Dict[str, Any]] = []
    llm_error: Optional[str] = None
    skip_reason: Optional[str] = None
    prompt_len = 0

    if not args_dict["disable_llm_grouping"]:
        prompt = get_prompt(batch_info, previous_title)
        prompt_len = len(prompt)
        print(
            f"group={group_info['group_index']}, l3_size={len(batch_info)}, brief_title_count={len(previous_title)}, prompt_len={prompt_len}"
        )
        if prompt_len > args_dict["max_prompt_len"]:
            skip_reason = (
                f"prompt_len_exceeds_limit: prompt_len={prompt_len}, max_prompt_len={args_dict['max_prompt_len']}"
            )
            parsed_output = []
            relation_output = []
        else:
            try:
                raw_output = call_llm(client, args_dict["model"], prompt)
                parsed_output = parse_llm_output(raw_output)
                relation_output = decorate_relations(parsed_output, batch_info)
            except Exception as exc:
                llm_error = str(exc)
                parsed_output = raw_output if raw_output is not None else ""

    out = {
        "related_l3_id_list": parsed_output,
        "previous_title": previous_title,
        "previous_title_item": previous_title_meta.get("previous_title_items", []),
        "l3_relation": relation_output,
        "group_index": group_info["group_index"],
        "group_size": len(batch_info),
        "group_total_caption_len": sum(len(str(x.get("caption", ""))) for x in batch_info.values()),
        "related_S4_id_list": group_info["related_S4_id_list"],
        "possible_related_l2_id_list": group_detail["possible_related_l2_id_list"],
        "possible_related_l3_id_list": group_detail["possible_related_l3_id_list"],
        "missing_related_S4_id_list": group_detail["missing_related_S4_id_list"],
        "missing_l2_to_l3_id_list": group_detail["missing_l2_to_l3_id_list"],
        "missing_l3_caption_id_list": group_detail["missing_l3_caption_id_list"],
        "source_related_S4_group_info": copy.deepcopy(group_info["source_related_S4_group_info"]),
        "step13_step2_2_input_info_l3_relation": {
            "related_s4_path": args_dict["related_s4_path"],
            "s4_to_l2_path": args_dict["s4_to_l2_path"],
            "l2_to_l3_path": args_dict["l2_to_l3_path"],
            "l3_order_path": args_dict["l3_order_path"],
            "l3_caption_path": args_dict["l3_caption_path"],
            "brief_title_dir": args_dict["brief_title_dir"],
            "group_index": group_info["group_index"],
            "prompt_input": batch_info,
            "prompt_previous_title": previous_title,
            "prompt": prompt,
            "prompt_len": prompt_len,
            "max_prompt_len": args_dict["max_prompt_len"],
            "model": args_dict["model"],
            "brief_title_group_found": previous_title_meta.get("brief_title_group_found", False),
            "merged_previous_title_count": previous_title_meta.get("merged_previous_title_count", 0),
        },
        "is_skipped": bool(skip_reason),
        "skip_reason": skip_reason,
        "raw_model_output": raw_output,
        "error": llm_error,
    }
    dump_json(save_path, out)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="step13/step2_2: map related S4 -> l2 -> l3, use l3 caption as prompt input and merged brief titles as prevent titles."
    )
    parser.add_argument(
        "--related-s4-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step7_find_related_S4\step2_merge_group\chunk_size_40000_overlap_10000\v3\step2_sorted_by_first\step2_0.7_1.7_0.8\merged_related_S4_info.json"
        ),
    )
    parser.add_argument(
        "--s4-to-l2-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step1_find_possible_related_l2_based_on_related_S4_id\no_related_S4_group_merge\possible_related_l2_based_on_related_S4_id.json"
        ),
    )
    parser.add_argument(
        "--l2-to-l3-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step1_2_l2_to_l3\l2_idx_to_l3_id.json"
        ),
    )
    parser.add_argument(
        "--l3-order-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step1_data_process\l3_detail_idxlist.json"
        ),
    )
    parser.add_argument(
        "--l3-caption-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step1_data_process\l3_detail.json"
        ),
    )
    parser.add_argument(
        "--brief-title-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step1_3_brief_title\v1\gpt-5.3-chat-latest"
        ),
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step13_find_related_l2_based_on_S4\step2_2_find_related_l3\v1_short_with_brief_title"
        ),
    )
    # parser.add_argument("--model", type=str, default="claude-sonnet-4-6")
    parser.add_argument("--model", type=str, default="gemini-3.1-pro-preview")
    parser.add_argument("--api-key", type=str, default=os.environ.get("OPENAI_API_KEY", ""))
    parser.add_argument("--base-url", type=str, default="https://api.vectorengine.ai/v1")
    parser.add_argument("--pool-size", type=int, default=12)
    parser.add_argument("--batch-limit", type=int, default=None)
    parser.add_argument("--max-prompt-len", type=int, default=70000)
    parser.add_argument("--disable-llm-grouping", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    groups = load_related_s4_groups(args.related_s4_path)
    s4_to_l2_map = load_s4_to_l2_map(args.s4_to_l2_path)
    l2_to_l3_map = load_l2_idx_to_l3_id_map(args.l2_to_l3_path)
    l3_rank = load_l3_order(args.l3_order_path)
    l3_caption_map = load_l3_caption_map(args.l3_caption_path)
    brief_title_group_map = load_group_brief_title_map(args.brief_title_dir)

    if args.batch_limit is not None:
        groups = groups[: args.batch_limit]

    out_dir = os.path.join(args.save_dir, args.model)
    out_dir = get_long_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    client: Optional[OpenAI] = None
    if not args.disable_llm_grouping:
        client = init_openai_client(args.api_key, args.base_url)

    args_dict = {
        "related_s4_path": args.related_s4_path,
        "s4_to_l2_path": args.s4_to_l2_path,
        "l2_to_l3_path": args.l2_to_l3_path,
        "l3_order_path": args.l3_order_path,
        "l3_caption_path": args.l3_caption_path,
        "brief_title_dir": args.brief_title_dir,
        "model": args.model,
        "max_prompt_len": args.max_prompt_len,
        "disable_llm_grouping": args.disable_llm_grouping,
    }

    tasks: List[Tuple[Any, ...]] = []
    outputs: List[Dict[str, Any]] = []
    for group in groups:
        batch_info, group_detail = build_l3_batch_info(
            group["related_S4_id_list"],
            s4_to_l2_map,
            l2_to_l3_map,
            l3_rank,
            l3_caption_map,
        )
        previous_title, previous_title_meta = build_previous_titles_from_brief_group(
            group["group_index"],
            group_detail["possible_related_l2_id_list"],
            brief_title_group_map,
        )
        save_path = os.path.join(out_dir, f"group_{group['group_index']}.json")

        if os.path.exists(get_long_path(save_path)):
            outputs.append(load_json(save_path))
            continue

        tasks.append((group, batch_info, group_detail, previous_title, previous_title_meta, args_dict, save_path))

    if tasks:
        print(f"len(tasks)={len(tasks)}")
        tasks = tasks[:10]
        worker = partial(process_group, client=client)
        with Pool(args.pool_size) as pool:
            outputs.extend(pool.map(worker, tasks))

    outputs = sorted(outputs, key=lambda x: numeric_sort_key(x.get("group_index", "")))
    print(f"done. total_groups={len(groups)} finished_groups={len(outputs)}")
    print(f"save_dir={out_dir}")


if __name__ == "__main__":
    main()
