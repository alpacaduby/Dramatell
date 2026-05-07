import argparse
import copy
import json
import os
from functools import partial
from multiprocessing.dummy import Pool
from typing import Any, Dict, List, Optional, Tuple

from openai import OpenAI
import sys
papth0=os.path.dirname(os.path.abspath(__file__))
sys.path.append(papth0)
sys.path.append(os.path.dirname(papth0))
sys.path.append(os.path.dirname(os.path.dirname(papth0)))
sys.path.append(os.path.dirname(os.path.dirname(os.path.dirname(papth0))))
print(sys.path)
from utils import call_llm,get_long_path



PROMPT_TEMPLATE = """
鎴戝皢涓轰綘鎻愪緵涓€涓弿杩拌棰戝唴瀹圭殑瀛楀吀 `info_dict`銆?
# 杈撳叆鏁版嵁鏍煎紡
- `info_dict` 鐨勬牸寮忎负 `{{idx: id_info}}`銆?
- `idx` 鏄?*鐗囨鐨勫敮涓€瀛楃涓叉爣璇?*锛屾墍鏈夌墖娈垫寜鏃堕棿椤哄簭鎺掑垪锛?*idx涓哄瓧绗︿覆绫诲瀷锛岀粷闈炴暟瀛楋紝绂佹杞崲涓烘暟瀛椼€佺姝㈢缉鍐欍€佺姝㈢紪閫?*銆?
- `id_info` 涓彲鑳藉寘鍚涓嬪瓧娈碉細
  - `caption`: 璇ョ墖娈电殑鐩磋鎻忚堪銆?
  - `implicit_info`: 璇ョ墖娈靛彲鑳介殣鍚殑淇℃伅銆?
  - `key_objects`: 璇ョ墖娈典腑鐨勫叧閿璞★紙鍙兘涓嶅叏锛夈€?
  
# 鏍稿績浠诲姟
# 鏍稿績浠诲姟
浣犵殑浠诲姟鏄細
1.  娣卞叆鍒嗘瀽鏁翠釜 `info_dict`锛屾⒊鐞嗘墍鏈夎棰戠墖娈电殑鏃堕棿绾夸笌鍐呭湪閫昏緫鍏宠仈銆俢aption鍙ユ湯鐨刐]涓殑鏁板瓧琛ㄧず鏃堕棿锛屾暟瀛楄秺灏忥紝鏃堕棿瓒婃棭銆?
2.  灏嗘墍鏈夌墖娈碉紙`idx`锛夋⒊鐞嗗苟鍒掑垎涓哄鏉?*鐙珛鐨勬晠浜嬬嚎/閫昏緫閾?*銆備负浜嗕繚璇佷富棰樼殑澶氭牱鎬у拰娣卞害锛屼綘**蹇呴』浠庝互涓嬬淮搴?*杩涜鎸栨帢鍜屽垎缁勶紝涓ユ牸閬靛畧浠ヤ笅纭€ц姹傦細

    1锛夊畯瑙備笌寰 
    - 鏍稿績瀹氫箟锛?灏嗛槓杩板悓涓€鏍稿績涓婚鐨勫畯瑙傝儗鏅?姒傚康鎬х墖娈碉紝涓庡叿浣撳睍鐜拌涓婚鐨勫井瑙傛儏鑺?缁嗚妭鐗囨缁勫悎鎴愪竴鏉＄嚎銆傚畠浣撶幇浜嗏€滄€讳笌鍒嗏€濈殑鍏崇郴銆?
    - 鍏抽敭鐗瑰緛锛?
        瑙嗚鍒囨崲锛?鏁呬簨绾夸細鍦ㄥ叏灞€瑙嗚锛堝鏃朵唬鑳屾櫙銆侀暱鏈熷叧绯汇€侀樀钀ュ绔嬶級鍜屽眬閮ㄧ壒鍐欙紙涓€娆″叿浣撶殑瀵硅瘽銆佷竴涓姩浣溿€佷竴涓満鏅級涔嬮棿鍒囨崲銆?
        浜掔浉鍗拌瘉锛?瀹忚鐗囨涓哄井瑙傜墖娈垫彁渚涜儗鏅拰鎰忎箟锛屽井瑙傜墖娈靛垯涓哄畯瑙傜墖娈垫彁渚涘叿浣撱€佺敓鍔ㄧ殑璇佹嵁銆?
    - 绀轰緥锛氬畯瑙傝搴︾墖娈典綋鐜颁簡A鍜孊闀挎湡鏁屽鐨勫叧绯伙紝灞€閮ㄨ搴︾墖娈靛垯璇︾粏鎻忚堪浜咥鍜孊鍦ㄤ竴娆″啿绐佷腑鐨勫叿浣撹涓恒€?
    
    2锛夊洜鏋滈摼鏉★細浼忕瑪銆佽捣鍥犱笌缁撴灉
    - 鏍稿績瀹氫箟锛?灏嗗湪鎯呰妭涓婂瓨鍦ㄥ墠鍚庨€昏緫鍏宠仈鐨勭墖娈典覆鑱旇捣鏉ワ紝鏋勫缓涓€鏉♀€滃洜涓篈锛屾墍浠锛岃繘鑰屽鑷碈鈥濈殑瀹屾暣浜嬩欢閾俱€?
    - 鍏抽敭鐗瑰緛锛?
        鏃堕棿椹卞姩锛?鐗囨涔嬮棿閫氬父鏈夋槑纭殑鏃堕棿鍏堝悗椤哄簭銆?
        閫昏緫渚濊禆锛?鍚庣画鐗囨鐨勫彂鐢燂紝鏄互鍓嶉潰鐗囨涓哄墠鎻愭垨鐩存帴缁撴灉銆?
        鍏宠仈寮哄害锛?鍏崇郴鍙互鏄己鍥犳灉锛堢洿鎺ュ鑷达級锛屼篃鍙互鏄急鍥犳灉锛堝垱閫犱簡鏉′欢/鍙兘鎬э級銆?
    - 绀轰緥锛氱墖娈典竴鎻忓啓浜嗕竴灏佷俊鐨勫唴瀹癸紝鐗囨浜屾弿鍐橝鎶婅繖灏佷俊浜ょ粰B锛岀墖娈典笁鎻忓啓B娌℃湁鏀朵俊锛孉寰堜激蹇冦€?
    - 绀轰緥锛氱墖娈典竴鎻忓啓A鑰冧笂澶у锛岀墖娈典簩鎻忓啓A鍜孊鍙傚姞绀惧洟锛岀墖娈典笁鎻忓啓A鍦ㄥぇ瀛﹂噷鍜孊鍥犱负鍏磋叮涓€鑷寸粨浜や簡濂藉弸銆傜墖娈典竴鐩告瘮鐗囨浜屼笉鏄壒鍒洿鎺ョ殑鍘熷洜锛屼絾鏄篃灏介噺鎶婅繖涓変釜鐗囨鍒嗘垚涓€缁勩€?
    
    3锛変汉鐗╂€ф牸銆佸懡杩愪笌鍏崇郴绾?
    - 鎻愬彇浠ョ壒瀹氫汉鐗╃殑鎬ф牸搴曡壊銆佹€ф牸杞彉銆佸懡杩愯捣浼忥紝鎴栦袱浜?澶氫汉鍏崇郴鍙戝睍涓烘牳蹇冪殑涓茶仈绾跨储銆?
    -鍏抽敭鐗瑰緛锛?
        浜虹墿涓績锛?杩欐潯绾跨储鐨勪富璇案杩滄槸鈥滄煇浜衡€濇垨鈥滄煇鍑犱汉鈥濄€?
        鍐呭湪椹卞姩锛?閲嶇偣鍦ㄤ簬灞曠幇浜虹墿鎬ф牸鐨勫叿璞″寲浣撶幇銆佷汉鐗╁唴蹇冪殑鍙樺寲銆佸姩鏈虹殑婕斿彉鎴栧叧绯荤殑鍗囨俯/闄嶆俯銆?
        闈炵嚎鎬э細 鍙兘鍖呭惈鍥炲繂銆佸績鐞嗘椿鍔ㄧ瓑锛屼笉瀹屽叏渚濊禆浜庡閮ㄤ簨浠剁殑绾挎€ф帹杩涖€?
    - 绀轰緥锛氣€淎鏈€鍒濈湅涓嶈捣B锛屾渶鍚庤棰嗗璐ｇ綒鈥濄€佲€淎涓嶣浠庡垵璇嗚浼氬埌鏈€缁堢粨涓虹敓姝讳箣浜も€濄€佲€淐鍦ㄧ粡鍘嗗娆℃尗鎶樺悗鎬ф牸閫愭笎榛戝寲鐨勮繃绋嬧€濓紝鈥淎澶氭鍜屼汉鍙戠敓鍐茬獊锛屼綋鐜板叾鑷偛鎬ф牸鐨勪簨浠垛€?
    
    4锛夋牳蹇冪墿浠?绾跨储娴佽浆绾?
    - 鎻愬彇浠ユ煇涓叧閿墿鍝佺殑鍑虹幇銆佷紶閫掋€佷涪澶卞強鍏跺浜虹墿/鎯呰妭浜х敓鐨勮繛閿佸弽搴斾负鏍稿績鐨勪覆鑱旂嚎绱€?
    - 绀轰緥锛氣€滀竴灏佸涔﹀湪涓変唬浜轰箣闂寸殑娴佽浆涓庣簿绁炰紶鎵库€濄€佲€滅绉樻棩璁版湰琚彂鐜板悗寮曞彂鐨勪竴绯诲垪瑙ｅ瘑涓庤拷韪€濄€?
    
    5锛変换鍔￠┍鍔細鐩爣銆佽繃绋嬩笌闃舵杈炬垚
    - 鏍稿績瀹氫箟锛?鍥寸粫涓€涓槑纭€佸叿浣撶殑浠诲姟鎴栬鍔紝灏嗗叾浠庤鍒掋€佹墽琛屽埌瀹屾垚锛堟垨澶辫触锛夌殑鍚勪釜鍏抽敭闃舵鍜屾楠や覆鑱旇捣鏉ャ€?
    - 鍏抽敭鐗瑰緛锛?
        鐩爣瀵煎悜锛?鏁存潯绾挎湁涓€涓竻鏅扮殑缁堟瀬鐩爣锛堝鈥滆耽寰楁瘮璧涒€濄€佲€滄壘鍒版煇浜衡€濄€佲€滃畬鎴愭煇涓」鐩€濓級銆?
        闃舵鎬э細 鎯呰妭閫氬父鍙互琚垝鍒嗕负鍑嗗銆佹墽琛屻€侀亣鍒伴殰纰嶃€佸厠鏈嶉殰纰嶃€佹渶缁堢粨鏋滅瓑娓呮櫚鐨勯樁娈点€?
    - 绀轰緥锛氣€淎鍙傚姞鍏ㄥ浗姣旇禌鐨勫畬鏁村鎴樹笌澶哄啝杩囩▼鈥濄€佲€滀紬浜哄悎鍔涘鎵句涪澶辩殑鍏抽敭璇佹嵁鈥濄€?
    
    6锛夋綔钘忓姩鏈轰笌闅愮鍏宠仈
    -  鎸栨帢琛ㄩ潰鎯呰妭涔嬩笅闅愯棌鐨勬繁灞傚姩鏈恒€佺瀵嗗叧绯绘垨闀挎湡鍥捐皨锛屽皢鏆楃ず杩欎簺鈥滄殫绾库€濈殑鐗囨鑱旂郴璧锋潵锛屾彮绀烘晠浜嬬殑鍙︿竴灞傞潰銆?
    - 绀轰緥锛氣€淎鏃╁勾璋嬪B涓嶆垚锛屽骞村悗鍙堝B鐨勫瀛愪笅鎵嬶紝浣撶幇浜咥闀挎湡鐨勫浠囧績鐞嗏€?
    - 绀轰緥锛?
        浼忕瑪 (idx 6): 鍦ㄤ竴娆″叕鍙歌仛浼氫笂锛屽钩鏃ュ拰鍠勭殑鍒樺壇鎬绘剰鍛虫繁闀垮湴瀵逛富瑙掕锛氣€滃勾杞讳汉锛屾湁鏃跺€欓€€涓€姝ユ墠鑳界湅寰楁洿杩溿€傗€?
        鏄鹃湶 (idx 14): 涓昏鐨勬牳蹇冮」鐩暟鎹娉勯湶锛岃€岀洃鎺ф樉绀哄垬鍓€诲湪浜嬪彂鍓嶆浘杩涘叆杩囨湇鍔″櫒鏈烘埧銆?
        鎻 (idx 25): 鍦ㄤ富瑙掕钁ｄ簨浼氶棶璐ｆ椂锛屽垬鍓€绘嬁鍑轰簡鍙︿竴浠藉畬鏁寸殑鏂规锛屽師鏉ヤ粬鏃╁凡瀵熻瀵规墜鍏徃鐨勯棿璋嶈涓猴紝鏁呮剰鐢ㄦ硠闇茬殑鍋囨暟鎹瀵煎鏂癸紝骞跺埄鐢ㄤ富瑙掔殑鍐插姩鎬ф牸瀹屾垚浜嗘暣涓竷灞€銆?
    
    7锛夐暅鍍忕粨鏋勶細骞宠銆佸鐓т笌鍙嶈
    - 鏍稿績瀹氫箟锛?鎵惧嚭鍦ㄧ粨鏋勩€佸満鏅€佹儏鎰熸垨涓婚涓婄浉浼兼垨鐩稿弽鐨勭墖娈碉紝灏嗗畠浠苟缃紝浠ュ舰鎴愬己鐑堢殑瀵规瘮銆佸懠搴旀垨鍙嶈鏁堟灉锛屾繁鍖栦富棰樸€?
    - 鍏抽敭鐗瑰緛锛?
        缁撴瀯鐩镐技鎬э細 涓や釜鎴栧涓墖娈靛彲鑳藉彂鐢熷湪鐩镐技鐨勫湴鐐广€佹椂闂达紙濡傞兘鏄啲澶╋級锛屾垨鍖呭惈鐩镐技鐨勫姩浣?瀵硅瘽銆?
        鍐呮兜宸紓鎬э細 灏界澶栭儴缁撴瀯鐩镐技锛屼絾浜虹墿鐨勫績澧冦€佸叧绯汇€佸澧冨嵈鍙戠敓浜嗗法澶у彉鍖栵紝浠庤€屼骇鐢熸垙鍓у紶鍔涖€?
    - 绀轰緥鈥滅涓€骞寸殑鍐ぉ鍜岀涓夊勾鐨勫啲澶╅兘寰堝瘨鍐凤紝绗竴骞村ぇ瀹堕綈鑱氫竴鍫傦紝绗笁骞村嵈娌″嚑涓汉鍥炲銆傗€?
    
    8锛夌浉杩戣〃杩扮墖娈?
    - 杈撳叆鏉愭枡涓彲鑳藉瓨鍦ㄥ涓唴瀹规暣浣撹涔夊樊涓嶅锛屽彧鏈夌粏寰尯鍒紝灏嗕粬浠悎骞朵负涓€缁勩€傛敞鎰忥紝杩欎釜鍒嗙粍鍙互鍜屽叾浠栧垎缁勫悎骞躲€?
    - 绀轰緥锛氳緭鍏ヤ腑鍖呮嫭 0:鈥淎鍜孊涓€璧峰紑杞﹀幓鍟嗗満鈥濓紝1:鈥淏寮€杞﹀甫A鍘诲晢鍦鸿喘鐗┾€濓紝2:鈥淎鍜孊鍦ㄥ晢鍦轰拱浜嗕笢瑗库€濓紝鍓嶄袱涓墖娈垫剰鎬濆樊涓嶅锛岃繖涓変釜鐗囨搴旇閮芥斁鍦ㄤ竴缁勶紝鑰屼笉鏄痆0,2]鍜孾1,2]

    **鏁呬簨绾跨‖鎬х害鏉?*锛?
    - **涓ョ浣跨敤瀹芥硾涓婚**锛堝鏃朵唬宸ㄥ彉銆佸搴敓娲汇€佺ぞ浼氬彉杩佺瓑锛夛紝涓婚蹇呴』鍍忎笂杩扮ず渚嬩竴鏍峰叿浣撱€佹湁鏄庣‘鐨勪富浣撳拰璧板悜銆?
    - 鏁呬簨绾块摼鏉″簲灏藉彲鑳介暱涓斿畬鏁淬€備緥濡傦紝鍏充簬鈥滃鍐槬鈥濈殑鏁呬簨绾匡紝蹇呴』鎶婂ス娆鸿礋浜恒€佽鍛婂彂銆佽璐ｇ綒鐨勬墍鏈夌浉鍏崇墖娈靛叏閮ㄦ敹褰曪紝涓嶈兘鍙綏鍒椾竴鍗娿€傚鏋滀袱鏉＄嚎鏈夋繁搴︿氦闆嗭紝鍙互鍚堝苟涓轰竴涓洿瀹屾暣鐨勪富棰樸€?
    - 鏋勬垚鏁呬簨绾跨殑鎵€鏈夌墖娈?*蹇呴』100%璐村悎璇ヤ富棰?*锛屾棤鍏炽€佷笉鍖归厤鐨勭墖娈?*缁濆涓嶅垪鍏?*锛屼繚璇佸垎缁勭簿绠€銆佷富棰樼函绮广€?
    - 涓€涓墖娈靛彲褰掑睘澶氫釜涓嶅悓鐨勬晠浜嬬嚎锛堜緥濡傛煇鐗囨鏃㈠睘浜庣墿浠剁嚎锛屼篃灞炰簬浜虹墿鍏崇郴绾匡級锛屼竴鏉℃晠浜嬬嚎鍙寘鍚笉杩炵画鐨勭墖娈点€?

3.  鍑嗙‘鍒楀嚭鏋勬垚姣忔潯鏁呬簨绾跨殑鎵€鏈夌墖娈垫爣璇嗐€?
4.  涓烘瘡鏉℃晠浜嬬嚎鎾板啓鎬荤粨 (`summary_brief`)锛氬瓧鏁扳増50脳璇ュ垎缁勭殑鐗囨鏁帮紝閲嶇偣浜や唬鍓ф儏鑴夌粶锛岃鐩栨墍鏈夋牳蹇冩儏鑺?缁嗚妭+闅愬惈淇℃伅锛?*蹇呴』鏍囨敞瀵瑰簲鐗囨ID锛堝ID:xxx锛?*锛岃鍦ㄦ€荤粨涓槑纭偣鍑哄摢涓墖娈礽d瀵瑰簲鍝釜淇℃伅銆?
5.  纭繚杈撳叆鐨勬瘡涓€涓猧dx閮借鍒嗛厤缁欒嚦灏戜竴鏉℃晠浜嬬嚎锛屽鏋滄病鏈夊悎閫傜殑绾匡紝蹇呴』鍗曠嫭鎴愪竴鏉°€?
6.  姣忎釜闆嗗悎搴斿綋**灏介噺瀹屾暣**锛屼緥濡傦細杈撳叆涓猴細{{a0:A蹇冩儏涓嶅ソ, a1:A鍦ㄨ彍甯傚満涔拌彍, a2:A鍜岃彍甯傚満鎽婁富鍚垫灦, a3:B鍦ㄥ叕鍙镐笂鐝瓆}锛屽垯[a0,a1,a2]搴斿綋鍒嗕负涓€缁勶紝鍥犱负a0鏆楃ず浜咥鍜屾憡涓诲惖鏋剁殑闂存帴鍘熷洜銆傝浠旂粏鍒嗘瀽涓嶅悓浜嬩欢鐨勫叧鑱旓紝鎵惧嚭瀹屾暣鐨勯€昏緫閾俱€?
7. 娉ㄦ剰锛岃緭鍏info_dict` 鐨勬牸寮忎负 `{{idx: id_info}}`銆?id_info鍖呭惈caption鍜宨mplicit_info銆傝繖浜涙枃鏈殑鍙ユ湯涓彲鑳芥湁鏁板瓧鏍囪瘑[0,1]銆傝繖浜涙暟瀛椾唬琛ㄤ簨浠跺彂鐢熺殑鏃堕棿锛屾暟瀛楄秺灏忔椂闂磋秺鏃┿€傝**鍔″繀涓嶈**鎶婅繖浜涙爣璇嗗綋鍋氬垎绫荤殑鍙傝€冧緷鎹紝璇?*鍔″繀涓嶈**鎶婅繖浜涙爣璇嗗綋鍋氬垎绫荤殑鍙傝€冧緷鎹紝鍙牴鎹甶dx杩涜鍒嗙被锛屽彧鏍规嵁idx杩涜鍒嗙被锛佷緥濡傝緭鍏ヤ负锛?
info_dict = {{
    17: {{
        "caption": "鐨囧笣鑳ょ鍓嶅線鏅粊瀹湅鏈涚殗鍚庯紝鍗庡澶囪喅钀界┖寮哄繊灞堣颈[0]",
        "implicit_info": "鍗庡浜夊疇澶辫触锛屽唴蹇冨厖婊′笉鐢樹笌鎬ㄦ€糩1]"
    }},
    26: {{
        "caption": "閫夌缁撴潫鐢勫瑳涓庣湁搴勬儨鍒紝鐨囧笣瀵圭攧瀣涘績鐢熷叴瓒2]",
        "implicit_info": "鐢勫瑳鍒濆叆瀹环灏卞紩璧峰笣鐜嬪叧娉紝鍛借繍鎮勭劧鏀瑰彉[2]"
    }},
    36: {{
        "caption": "鍗庡寰楃煡鐢勫瑳浣忓瀹夋帓锛屽績鐢熶笉婊℃殫涓墦鍘媅4]",
        "implicit_info": "鍗庡蹇屾儺鐢勫瑳锛屽紑濮嬩富鍔ㄩ拡瀵规柊浜篬4]"
    }}
}}
濡傛灉浣犺涓?7鍜?6鏈夊叧绯伙紝鍒欏垎缁勫簲琛ㄧず涓篬17,36]锛屼笉鍙互鍐欐垚[0,1,4]


# 鍒嗙粍涓庢弿杩板己鍒惰鍒?
0.  **鍒╃敤鎵€鏈夌粨鏋勫寲淇℃伅**锛氫綘蹇呴』缁煎悎鍒╃敤 `id_info` 瀛楀吀涓殑鎵€鏈変俊鎭€俙caption` 鎻忚堪浜嗗熀鏈涓猴紝鑰?`implicit_info`, `key_objects`, `event_correlations` 鎻愪緵浜嗙悊瑙ｄ簨浠舵繁灞傞€昏緫鐨勫叧閿嚎绱€備緥濡傦紝`event_correlations` 涓彁鍒扮殑鍥犳灉鍏崇郴鏄瀯寤轰簨浠堕摼鏉＄殑鏍稿績渚濇嵁銆?
1.  **涓婚鍛藉悕瑙勫垯**锛氫富棰樺繀椤诲寘鍚叿浣撶殑浜虹墿/鐗╀欢/琛屼负璧板悜锛岀姝㈠娉涚缁熴€?
2.  **鐗囨鍖归厤瑙勫垯**锛氫粎淇濈暀璐村悎褰撳墠鏁呬簨绾夸富棰樼殑鐗囨锛屾棤鍏崇墖娈靛繀椤诲墧闄ゃ€?
3.  **浜嬩欢鏋勬垚鐨勭伒娲绘€?*锛?
    *   **涓€涓簨浠跺彲浠ョ敱澶氫釜搴忓彿涓嶈繛缁殑鐗囨鏋勬垚銆?*
    *   **涓€涓墖娈典篃鍙互琚鐢ㄤ簬鎻忚堪澶氫釜涓嶅悓鐨勪簨浠躲€?*
4.  **ID寮哄埗鏍￠獙瑙勫垯**锛?
    *   浠呬娇鐢╜info_dict`涓?*鐪熷疄瀛樺湪鐨勫瓧绗︿覆idx**锛屼弗绂佺敓鎴愪换浣曡緭鍏ヤ腑娌℃湁鐨勬爣璇嗐€?
    *   绂佹灏嗗瓧绗︿覆idx杞崲涓烘暟瀛椼€佺畝鍐欍€佹浛鎹㈠瓧绗︼紝蹇呴』瀹屽叏鍘熸牱澶嶅埗銆?


# 杈撳嚭鏍煎紡瑕佹眰锛坄idx`锛夛紝**蹇呴』涓ユ牸鍘熸牱浣跨敤杈撳叆涓殑瀛楃涓瞚dx锛屼笉寰椾慨鏀广€佽浆鏁板瓧銆佺畝鍐欍€佹柊澧?*銆?
1.  **鍞竴杈撳嚭**锛氭渶缁堢殑杈撳嚭蹇呴』鏄竴涓狫SON鏍煎紡鐨勫垪琛?list)銆?
2.  **鍒楄〃鍏冪礌**锛氬垪琛ㄤ腑鐨勬瘡涓厓绱犻兘鏄竴涓瓧鍏?dict)锛岃瀛楀吀蹇呴』鍖呭惈浠ヤ笅閿細
    -   `"caption_id"`: (list of strings) 缁勬垚璇ヤ簨浠剁殑鎵€鏈夌墖娈电殑**瀛楃涓叉爣璇嗗垪琛?*锛屼弗鏍煎師鏍蜂娇鐢ㄨ緭鍏dx銆?
    -   `"title"`: (string) 璇ヤ簨浠剁殑涓枃涓婚銆?
    -   `"summary_brief"`: (string) 瀵硅浜嬩欢鐨勭畝鐭€荤粨銆傚湪鎬荤粨鏃舵爣娉ㄤ俊鎭嚭澶勶紝鍗充粠鍝釜鐗囨id涓緱鍒拌淇℃伅銆?
3.  **鏍煎紡绀轰緥**锛?
    -   杈撳叆: `{{'test_0': {{'caption': 'A鍜孊涓婁簡涓€杈嗚豹鍗庤娇杞0]'}}, 'test_1': {{'caption': 'A鍜孊寮€杞﹀墠寰€鍏洯[2]'}}}}`
    -   杈撳嚭: `[{{"caption_id": ["test_0", "test_1"], "title":"AB涔樿溅鍘诲叕鍥?,"summary_brief": "A鍜孊涓€鍚屼箻杞?test_0涓殑[0]锛夛紝寮€杞﹀墠寰€鍏洯锛坱est_1涓殑[2]锛?,""}}]`
4.  **涓ユ牸鎬?*锛氶櫎浜嗚繖涓狫SON鏍煎紡鐨勫垪琛ㄥ锛岀粷瀵逛笉瑕佽緭鍑轰换浣曞叾浠栬В閲娿€佽鏄庛€佷粙缁嶆垨浠讳綍鏃犲叧鏂囧瓧銆?
5.  **璇█**锛氭墍鏈夎緭鍑哄唴瀹瑰繀椤讳负涓枃銆?
6.  **鏈夋晥鎬?*锛氳鍔″繀纭繚杈撳嚭鏄竴涓弗鏍兼湁鏁堢殑JSON鏍煎紡銆傜‘淇濊緭鍑烘彁鍙婄殑id鍧囧湪杈撳叆鐨刬nfo_dict涓紝鏃犳柊澧炪€佹棤淇敼銆?


鐜板湪锛岃澶勭悊浠ヤ笅 info_dict锛?
{info_dict}
""".strip()


# def get_long_path(path: str) -> str:
#     abs_path = os.path.abspath(path)
#     if os.name == "nt" and not abs_path.startswith("\\\\?\\"):
#         return f"\\\\?\\{abs_path}"
#     return abs_path


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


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


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("缂哄皯 API Key锛岃閫氳繃 --api-key 鎻愪緵")
    return OpenAI(api_key=api_key, base_url=base_url)


def get_prompt(info_dict: Dict[str, Dict[str, Any]]) -> str:
    return PROMPT_TEMPLATE.format(info_dict=info_dict)


# def call_llm(model_name: str, question: str, client: OpenAI) -> str:
#     response = client.chat.completions.create(
#         model=model_name,
#         messages=[{"role": "user", "content": [{"type": "text", "text": question}]}],
#     )
#     content = response.choices[0].message.content or ""
#     if isinstance(content, list):
#         parts: List[str] = []
#         for item in content:
#             if isinstance(item, dict) and item.get("type") == "text":
#                 parts.append(item.get("text", ""))
#             else:
#                 parts.append(str(item))
#         return "".join(parts)
#     return str(content)


def normalize_key_objects(value: Any) -> List[Any]:
    if value is None:
        return []
    if isinstance(value, list):
        return value
    if isinstance(value, str):
        value = value.strip()
        return [value] if value else []
    return [value]


def load_summary_s1_from_dir(input_dir: str) -> Dict[int, Dict[str, Any]]:
    input_dir = get_long_path(input_dir)
    if not os.path.isdir(input_dir):
        raise FileNotFoundError(f"input dir not found: {input_dir}")

    result: Dict[int, Dict[str, Any]] = {}
    for name in os.listdir(input_dir):
        if not name.endswith(".json"):
            continue
        stem = os.path.splitext(name)[0]
        if not stem.isdigit():
            continue

        idx = int(stem)
        path = os.path.join(input_dir, name)
        data = load_json(path)
        summary_s1 = data.get("summary_S1", {}) if isinstance(data, dict) else {}
        if not isinstance(summary_s1, dict):
            summary_s1 = {}

        caption = summary_s1.get("summary_S1_caption", "")
        keywords = summary_s1.get("summary_S1_keywords", {})
        if not isinstance(keywords, dict):
            keywords = {}

        result[idx] = {
            "summary_S1_caption": caption,
            "summary_S1_keywords": keywords,
            # "raw_summary_S1": summary_s1,
            "from_file": path,
        }

    return {k: result[k] for k in sorted(result)}

def split_dict_v2(
    data: Dict[int, Dict[str, Any]],
    chunk_size: int = 10000,
    overlap: int = 0,
) -> List[Dict[int, Dict[str, Any]]]:
    """
    鎸夊瓧绗﹂暱搴︽媶鍒嗗瓧鍏革紝骞跺湪鐩搁偦鍧椾箣闂翠繚鐣欏熬閮ㄩ噸鍙犲唴瀹广€?

    杩欓噷涓嶅啀渚濊禆 `key_int_id_value_l2_id_dict`锛屽洜涓哄師閫昏緫鐢ㄥ悓涓€浠芥槧灏勫仛
    `!=` 鍒ゆ柇瀹為檯涓婃病鏈変换浣曟湁鏁堜俊鎭紝灞炰簬浼潯浠讹紝瀹规槗璁╀汉璇В銆?
    """
    result: List[Dict[int, Dict[str, Any]]] = []
    current_chunk: List[Tuple[int, Dict[str, Any]]] = []
    current_length = 0

    def get_overlap_elements(
        chunk: List[Tuple[int, Dict[str, Any]]],
        max_overlap: int,
    ) -> Tuple[List[Tuple[int, Dict[str, Any]]], int]:
        reversed_chunk = list(reversed(chunk))
        total = 0
        overlap_elements: List[Tuple[int, Dict[str, Any]]] = []
        for item in reversed_chunk:
            item_len = len(str(item[1]))
            if total + item_len > max_overlap:
                break
            overlap_elements.append(item)
            total += item_len
        return list(reversed(overlap_elements)), total

    for key, value in data.items():
        value2=copy.deepcopy(value)
        if 'from_file' in value2:
            value2.pop('from_file')
        item_length = len(str(value2))
        if current_chunk and current_length + item_length > chunk_size:
            print('chunk_len: ',current_length)
            result.append(dict(current_chunk))
            overlap_elements, overlap_len = get_overlap_elements(current_chunk, overlap)
            current_chunk = overlap_elements
            current_length = overlap_len

        current_chunk.append((key, value))
        current_length += item_length

    if current_chunk:
        result.append(dict(current_chunk))

    return result

def split_dict_v3(data: Dict[int, Dict[str, Any]], chunk_num: int) -> List[Dict[int, Dict[str, Any]]]:
    if chunk_num <= 0:
        raise ValueError("chunk_num must be > 0")
    items = list(data.items())
    if not items:
        return []
    if chunk_num >= len(items):
        return [dict(items)]

    out: List[Dict[int, Dict[str, Any]]] = []
    for i in range(0, len(items), chunk_num):
        out.append(dict(items[i : i + chunk_num]))
    return out


def map_summary_s1_for_prompt(batch: Dict[int, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    info_dict: Dict[str, Dict[str, Any]] = {}
    # print('batch_len:',len(str(batch)))
    for idx, item in batch.items():
        keywords = item.get("summary_S1_keywords", {}) or {}
        implicit_info = keywords.get("implicit_info", "") if isinstance(keywords, dict) else ""
        key_objects = normalize_key_objects(keywords.get("key_objects", [])) if isinstance(keywords, dict) else []

        info_dict[str(idx)] = {
            "caption": item.get("summary_S1_caption", ""),
            "implicit_info": implicit_info,
            "key_objects": key_objects
        }
    return info_dict


def decorate_relations(
    parsed_output: Any,
    batch_raw_info: Dict[int, Dict[str, Any]],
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

        normalized_ids: List[int] = []
        from_caption: Dict[int, Any] = {}
        from_keywords: Dict[int, Any] = {}
        from_file: Dict[int, Any] = {}

        for rid in raw_ids:
            try:
                idx = int(rid)
            except Exception:
                continue
            if idx not in batch_raw_info:
                continue
            normalized_ids.append(idx)
            from_caption[idx] = batch_raw_info[idx].get("summary_S1_caption", "")
            from_keywords[idx] = batch_raw_info[idx].get("summary_S1_keywords", {})
            from_file[idx] = batch_raw_info[idx].get("from_file", "")
            # from_all_info[idx] = batch_raw_info[idx].get("raw_summary_S1", {})

        normalized_ids = sorted(set(normalized_ids))
        # if len(normalized_ids) < 2:
        #     continue

        decorated.append(
            {
                "related_summary_S1_id_list": normalized_ids,
                "len_related_summary_S1_id_list": len(normalized_ids),
                'summary_S2_caption(tmp)':item.get("summary_brief", ""),
                "from_summary_S1_caption": from_caption,
                "from_summary_S1_keywords": from_keywords,
                "from_summary_S1_file": from_file,
                
            }
        )

    return decorated


def process_one_batch(task: Tuple[Any, ...], client: OpenAI) -> None:
    batch_index, batch_info, model, save_path = task

    prompt_input = map_summary_s1_for_prompt(batch_info)
    print('len(str(prompt_input)):',len(str(prompt_input)))
    prompt = get_prompt(prompt_input)
    print('len(prompt):',len(prompt))


    raw_output: Optional[str] = None
    parsed_output: Any = None
    relation_output: List[Dict[str, Any]] = []
    error: Optional[str] = None

    try:
        raw_output = call_llm(client,model, prompt,)
        parsed_output = parse_llm_output(raw_output)
        relation_output = decorate_relations(parsed_output, batch_info)
    except Exception as exc:
        error = str(exc)
        if raw_output is None:
            raw_output = ""
        parsed_output = raw_output

    out = {
        "related_summary_S1_id_list": parsed_output,
        "summary_S1_relation": relation_output,
        "step4_input_info_summary_S1_relation": {
            "prompt": prompt,
            "prompt_input": prompt_input,
            "batch_index": batch_index,
            "batch_summary_S1_ids": sorted(batch_info.keys()),
            "batch_summary_S1_info": copy.deepcopy(batch_info),
            "model": model,
        },
        "raw_model_output": raw_output,
        "error": error,
    }
    dump_json(save_path, out)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="step4: 鏌ユ壘澶氫釜 summary_S1 涔嬮棿鐨勫叧绯?)
    parser.add_argument(
        "--input-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step3_summary_l2brief_to_S1\step3_summary\find_related_l2_overlap_woPossibleRelatedId_complete_gptog_refine\chunk_num_2\merge_similar_thresh_0.7\step2_sorted_by_first\step2_0.6_1.6_0.7_\v3\gpt-5.3-chat-latest",
        help="step3_summary/v1.py 鐨勮緭鍑虹洰褰曪紙鍖呭惈 0.json,1.json,...锛?,
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028\step4_summary_S1_to_S2\step1_find_related_summary_S1\find_related_summary_S1_inchunk_v2",
    )
    parser.add_argument("--chunk-num", type=int, default=60, help="鎸夐『搴忓垎缁勶紝姣忕粍鍖呭惈鐨?summary_S1 涓暟")
    parser.add_argument(
        "--model_list",
        nargs="+",
        # default=[ ],
        default=[ "gpt-5.3-chat-latest","gemini-3.1-pro-preview",
                 ],
        help="瑕佽皟鐢ㄧ殑妯″瀷鍒楄〃",
    )
    parser.add_argument("--pool-size", type=int, default=20)
    parser.add_argument("--batch-limit", type=int, default=None)
    parser.add_argument(
        "--api-key",
        type=str,
        default="",
        help="LLM API key",
    )
    parser.add_argument(
        "--base-url",
        type=str,
        default="https://api.vectorengine.ai/v1",
        help="LLM API base URL",
    )
    
    parser.add_argument("--chunk-size", type=int, default=20000, help="鎸夐『搴忓垎缁勶紝姣忕粍鍖呭惈鐨?summary_S1 涓暟")
    parser.add_argument("--overlap", type=int, default=2000, help="鍒嗙粍涔嬮棿鐨勯噸鍙犳暟閲?)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client = init_openai_client(args.api_key, args.base_url)

    summary_s1_all = load_summary_s1_from_dir(args.input_dir)
    print(f"num summary_S1: {len(summary_s1_all)}")
    if not summary_s1_all:
        raise ValueError("鏈湪 input-dir 涓壘鍒板彲鐢ㄧ殑 *.json summary_S1 鏂囦欢")

    # batches = split_dict_v3(summary_s1_all, chunk_num=args.chunk_num)
    batches = split_dict_v2(summary_s1_all, chunk_size=args.chunk_size,
                            overlap=args.overlap)
    if args.batch_limit is not None:
        batches = batches[: args.batch_limit]
    
    print('total_batches:',len(batches))
    
    for model in args.model_list:
        # model_save_dir = os.path.join(args.save_dir, f"chunk_num_{args.chunk_num}", model)
        model_save_dir = os.path.join(args.save_dir, f"chunk_size_{args.chunk_size}_overlap_{args.overlap}", model)
        model_save_dir=get_long_path(model_save_dir)
        os.makedirs(model_save_dir, exist_ok=True)

        tasks: List[Tuple[Any, ...]] = []
        for i, batch in enumerate(batches):
            save_path = os.path.join(model_save_dir, f"batch_{i}.json")
            if os.path.exists(save_path):
                print(f"skip existing: {save_path}")
                continue
            tasks.append((i, batch, model, save_path))

        if tasks:
            print(f"processing {len(tasks)} batches")
            # tasks=tasks[:10]
            worker = partial(process_one_batch, client=client)
            with Pool(args.pool_size) as pool:
                pool.map(worker, tasks)
            
            # for task in tasks:
            #     process_one_batch(task, client=client)
        else:
            print("no new batches to process")

        # merged: List[Dict[str, Any]] = []
        # for name in os.listdir(get_long_path(model_save_dir)):
        #     if not name.startswith("batch_") or not name.endswith(".json"):
        #         continue
        #     data = load_json(os.path.join(model_save_dir, name))
        #     for item in data.get("summary_S1_relation", []) or []:
        #         if isinstance(item, dict):
        #             merged.append(item)

        # merged = sorted(merged, key=lambda x: x.get("related_summary_S1_id_list", [10**9])[0])
        # merged_save_path = os.path.join(model_save_dir, "merged_related_summary_S1_info.json")
        # dump_json(merged_save_path, merged)

        # print(f"done. merged_relations={len(merged)}")
        # print(f"save_dir={model_save_dir}")


if __name__ == "__main__":
    main()
