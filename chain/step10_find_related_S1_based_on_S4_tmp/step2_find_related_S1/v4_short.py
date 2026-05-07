import argparse
import copy
import json
import os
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


PROMPT_TEMPLATE = """
娴ｇ姵妲告稉鈧稉顏囩カ濞ｈ京娈戣ぐ杈潒閸撗勬拱閸掑棙鐎界敮鍫涒偓浣规櫊娴滃袙閺嬪嫪绗撶€硅泛鎷伴崙娲暯娴滄亽鈧倹鍨滅亸鍡曡礋娴ｇ姵褰佹笟娑楃娑擃亝寮挎潻鎷岊潒妫版垹澧栧▓鍏镐繆閹垳娈戠€涙鍚€ `info_dict`閵?
# 鏉堟挸鍙嗛弫鐗堝祦閺嶇厧绱℃稉搴ば掗弸鎰潐閸?- 閺佺増宓侀弽鐓庣础閿涙瓪{{idx: id_info}}`閵?- `idx`閿涙氨澧栧▓鐢垫畱**閸烆垯绔寸€涙顑佹稉鍙夌垼鐠?*閵嗗倻绮风€甸€涚瑝閸欘垯鎱ㄩ弨骞库偓浣风瑝閸欘垳缂夐崘娆嶁偓浣风瑝閸欘垵娴嗘稉鐑樻殶鐎涙ぜ鈧?- `id_info` 閸栧懎鎯堥敍?  - `caption`: 閻楀洦顔岄惃鍕€冪仦鍌滄暰闂堛垺寮挎潻鑸偓?  - `implicit_info`: 閻楀洦顔岄梾鎰儓閻ㄥ嫭绻佺仦鍌欎繆閹垱鍨ㄥ婊冨酱鐠囧秲鈧?- **閺冨爼妫跨痪鑳掗弸鎰潐閸?*閿涙碍鏋冮張顒€褰為張顐ゆ畱 `[閺佹澘鐡` 娴狅綀銆冩禍瀣╂閸欐垹鏁撻惃鍕闂傝揪绱欓弫鏉跨摟鐡掑﹤鐨弮鍫曟？鐡掑﹥妫敍澶堚偓?*濞夈劍鍓伴敍姘稑韫囧懘銆忛崚鈺冩暏鏉╂瑤閲滈弫鏉跨摟閺夈儲甯圭€甸棿绨ㄦ禒鍓佹畱閸撳秴鎮楅柅鏄忕帆娑撳骸娲滈弸婊冨彠缁紮绱濇担鍡楁躬閺堚偓缂佸牐绶崙鐑樻閿涘瞼绮风€靛湱顩﹀銏犵殺鏉╂瑤绨洪弫鏉跨摟瑜版挸浠涢悧鍥唽閻ㄥ嚘D閿涘苯褰ч懗鍊熺翻閸戝搫鐡х粭锔胯 `idx`閿?*

# 閺嶇绺炬禒璇插閿涙碍绻佹惔锔藉腹閻炲棔绗岄崚娑欐煀閹傚瘜妫版ɑ褰侀崣?娑撳秷顩﹂崑婊呮殌閸︺劏銆冮棃銏㈡畱濞翠焦鎸夌拹锕€褰婃禍瀣剁磼娴ｇ娀娓剁憰浣稿剼娓氾附甯伴崪宀€绱崜褌绔撮弽鍑ょ礉娴溿倕寮跺В鏂款嚠鐠恒劌瀹抽弸浣搞亣閻ㄥ嫮澧栧▓纰夌礉缂佹挸鎮?`caption` 閸?`implicit_info`閿涘本瀵查幒妯哄毉**閳ユ粓娓剁憰浣圭箒鎼达附鈧繆鈧啯澧犻懗钘夊絺閻滄壆娈戦崘鍛躬闁槒绶垾?*閿涘苯鑻熼幑顔筋劃鐠佹崘顓搁崚娑欐煀閹呮畱閺佸懍绨ㄧ痪澶稿瘜妫版ǜ鈧倷缍旀稉杞扮娑擃亜鍤０妯规眽閿涘奔缍橀棁鈧憰浣风矤娑撳秴鎮撶憴鎺戝閹繆鈧啫澧介幆鍜冪礉楠炴湹绗栫敮灞炬箿娴ｇ姵澹橀崙鐑樻降閻ㄥ嫪瀵屾０妯哄讲娴犮儱绱╃€电厧顒熼悽鐔剁矤娑撳秴鎮撶憴鍡氼潡閻绶熼崜褌缍旈妴鍌欑伐婵″偊绱伴崜褎鍎忔い鍝勭碍閹诲繗鍫稉鐚寸窗閳ユ穾閺佹瑤绱癇瀵板牆顦块惌銉ㄧ槕閿涘瓓閸滃瓑閸忓磭閮寸€靛棗鍨忛敍瀛嬮崷銊ヤ紣娴ｆ粈绗傞幐鍥ь嚤B閳ユ繐绱濋崚娆庡瘜妫版ê褰叉禒銉︽Ц閳ユ窂閻ㄥ嫪绱径姘冲鐢牃鈧?
鐠囬攱鐗撮幑顔讳簰娑撳鈧劖绻佹惔锔垮瘜妫版顫嬬憴鎺嬧偓鎴ｇ箻鐞涘本瀵查幒姗堢礄娴兼ê鍘涢幓鎰絿閸忓疇浠堢捄銊ュ婢堆佲偓渚€娈ｉ崥顐′繆閹垱绻侀惃鍕瘜妫版﹫绱氶敍?
1. 閼藉娉ч悘鎵殠娑撳酣娈ｇ粔妯烘礈閺?(Hidden Causality & Foreshadowing)
   - 閹告牗甯㈢悰銊╂桨閻鎶€閺冪姴鍙ч敍灞界杽閸掓瑥鐡ㄩ崷銊ュ繁闁槒绶崗瀹犱粓閻ㄥ嫧鈧粈绱＄粭?閸欐垿鍙?閻栧棗褰傞垾婵嬫懠閺壜扳偓?
   - 閸掓稒鏌婄粈杞扮伐閿涙矮绗夌憰浣稿涧閸愭瑢鈧穾閸滃瓓閸氬灚鐏﹂垾婵撶礉鐟曚礁鍟撻垾娣庨惃鍕毐閺堢喕鍤滈崡鎴濈妇閻炲棗顩ф担鏇烆嚤閼峰瓨娓剁紒鍫滅瑢B閻ㄥ嫬鍠呯憗鍌椻偓婵撶礄缁捐法鍌ㄩ崣顖濆厴閺侊絽绔烽崷銊ュ閺堢儩鐞氼偄鎷烽悾銉ф畱缂佸棜濡稉顓ㄧ礆閵?
2. 娴滆櫣澧块弳妤呮桨閵嗕礁濮╅張鐑樼川閸欐ü绗岄崗宕囬兇閺嗘绁?(Character Subtext & Relationship Shifts)
   - 閸忚櫕鏁炴禍铏瑰⒖閹勭壐閻ㄥ嫬顦查弶鍌涒偓褋鈧胶鐝涢崷铏规畱閺嗘ぞ鑵戞潪顒€褰夐妴浣瑰灗鐞涖劑娼伴崪宀冪毉娑撳娈戦弶鍐ㄥ/閹懏鍔呴崡姘礄閵?
   - 閸掓稒鏌婄粈杞扮伐閿涙矮绗夐崘娆屸偓娣庨崪瀛嬬拋銈堢槕閻ㄥ嫯绻冪粙瀣р偓婵撶礉閸愭瑢鈧窅婵″倷缍嶉崷銊ヮ樋濞喡ょ槸閹侯澀鑵戦柅鎰瑤閻★箒袙A閻ㄥ嫰妲绘径鍥ц嫙閸欐牕绶辨穱鈥叉崲閳ユ縿鈧?
3. 閺嶇绺鹃幇蹇氳杽/閸忔娊鏁痪璺ㄥ偍閻ㄥ嫭绁︽潪顑跨瑢閸欏秴娅?(Motif & MacGuffin Dynamics)
   - 鏉╁€熼嚋閺屾劒閲滈崗鎶芥暛閻椻晛鎼ч幋鏍︿繆閹垽绱欐俊鍌欑鐏忎椒淇婇妴浣风娑擃亣鐨懛鈧妴浣风缁楁棃鎸堕敍澶屾畱娴肩娀鈧帪绱濋崣濠傚従鐎佃澧嶉張澶嬪复鐟欙箒鈧懎鎳℃潻鎰畱鏉╃偤鏀ｉ弨鐟板綁閵?
   - 閸掓稒鏌婄粈杞扮伐閿涙埃鈧粈绔存禒鍊熸珓閸嬪洩鍌ㄩ幎銉ユ躬娑撳閲滈柈銊╂，闂傚娈戝ù浣芥祮娑撳骸绱╅崣鎴犳畱娣団€叉崲閸楄鲸婧€閳ユ縿鈧?
4. 闂€婊冨剼鐎靛湱鍙庢稉搴㈠灆閸撗冨冀鐠?(Mirroring & Dramatic Irony)
   - 閹垫儳鍤紒鎾寸€惄闀愭妧娴ｅ棗顦╂晶?韫囧啫顣ㄩ幋顏嗗姧閻╃寮介惃鍕濞堢绱濊ぐ銏″灇瀵櫣鍎撻惃鍕嚠濮ｆ梹鍨ㄩ崨鍊熺箥閻ㄥ嫬妲诲鍕┾偓?
   - 閸掓稒鏌婄粈杞扮伐閿涙埃鈧粎顑囨稉鈧獮缈犵船閺勭喐宕搁張鍫滅瑢缁楊兛绗侀獮缈犵船閸欐稐缈扮粋鑽ゆ畱闂€婊冨剼鐎靛湱鍙庨垾婵撶幢閹存牑鈧穾閼奉亙浜掓稉鍝勬躬缁犳顓窧閿涘苯鍙剧€圭偘绔撮惄纾嬵潶B閸欏秴鎮滈惄鎴炲付閳ユ縿鈧?
5. 鏉╃偟骞嗘禒璇插/婢舵碍鏌熺憴鎺戝 (Multi-party Struggle & Task Execution)
   - 閸ュ绮稉鈧稉顏呯壋韫囧啰娲伴弽鍥风礉濮婂磭鎮婃稉宥呮倱娴滆櫣澧块崷銊︽娑擃叀绻樼悰宀€娈戦梼鑽ゎ暡閵嗕礁宕楅崝鈺€绗岄崡姘礄鏉╁洨鈻奸妴?
# 閸掑棛绮嶆稉搴㈡櫊娴滃鍤庣涵顒佲偓褏瀹抽弶?1. **閹锋帞绮烽獮鍐茬剨**閿涙矮寮楃粋浣峰▏閻劉鈧粍妫╃敮鍝ユ晸濞茬儵鈧縿鈧讲鈧粍妞傛禒锝呭綁鏉╀讲鈧縿鈧讲鈧粈姹夐悧鈺冪病閸樺棌鈧繄鐡戠€硅姤纭炬稉濠氼暯閵嗗倷瀵屾０妯荤垼妫版ê绻€妞よ鍎氭稉鈧柈銊ヤ簳閸ㄥ鍋撻悿鎴濈毈鐠囧娈戦崥宥呯摟閿涘苯瀵橀崥顐ｆ绾喚娈戞稉璁崇秼閸滃本鐗宠箛鍐ㄥ暱缁愪降鈧?2. **鐎逛胶宸卞В瀣簰閻ㄥ嫮鍑界划瑙勨偓?*閿涙碍鐎幋鎰櫊娴滃鍤庨惃鍕濞?*韫囧懘銆?00%鐠愭潙鎮庣拠銉︾壋韫囧啴鈧槒绶?*閵嗗倹妫ら崗宕囧濞堢數绮风€甸€涚瑝閼虫垝璐熸禍鍡楀櫨閺佹媽鈧苯顢ｉ崗銉ｂ偓?3. **閸忋劏顩惄鏍︾瑢閻欘剛鐝涢幀?*閿?
   - 鏉堟挸鍙嗛惃鍕槨娑撯偓娑?`idx` 韫囧懘銆忛懛鍐茬毌瑜版帒鐫樻禍搴濈閺夆剝鏅犳禍瀣殠閵嗗倽瀚㈤弻鎰濞堥潧鐤勯崷銊︽￥濞夋洖缍婇崗銉ゆ崲娴ｆ洖顦查弶鍌炩偓鏄忕帆缁惧尅绱濋崗浣筋啅閸楁洜瀚幋鎰殠閵?
   - 娑撯偓娑擃亞澧栧▓闈涘讲娴犮儱鐫樻禍搴☆樋娑擃亙绗夐崥宀€娈戦弫鍛皑缁惧尅绱欐笟瀣洤閺屾劗澧栧▓鍨＆閺勵垳澧挎禒鍓佸殠缁鳖澁绱濇稊鐔告Ц娴滆櫣澧挎鎴濆鏉烆剚濮岄悙鐧哥礆閵?
4. **韫囧懘銆忕紒鎾虫値濞ｅ崬鐪版穱鈩冧紖**閿涙艾婀幘鏉垮晸閹崵绮ㄩ弮璁圭礉韫囧懘銆忔担鎾跺箛娴ｇ姵妲告俊鍌欑秿闁俺绻?`implicit_info` 鐏忓棜绻栨禍娑氬濞堝吀瑕嗛懕鏃囨崳閺夈儳娈戦敍宀冪槈閺勫簼缍橀惃鍕瀻缂佸嫭妲搁垾婊呯病鏉╁洦鈧繆鈧啠鈧繄娈戦妴?
# 鏉堟挸鍤弽鐓庣础瀵搫鍩楃憰浣圭湴
娴ｇ姴绻€妞?*娑撴柨褰ч懗?*鏉堟挸鍤稉鈧稉顏冨紬鐠嬨劎娈?JSON 閺嶇厧绱￠惃鍕灙鐞?(list)閵嗗倻绮风€甸€涚瑝鐟曚浇绶崙杞版崲娴ｆ洖鍙炬禒鏍掗柌濞库偓浣稿鐟封偓閹?Markdown 閹绘劗銇氱拠顓濈婢舵牜娈戦弮鐘插彠閺傚洤鐡ч妴?# 鏉堟挸鍤弽鐓庣础鐟曚焦鐪伴敍鍧刬dx`閿涘绱?*韫囧懘銆忔稉銉︾壐閸樼喐鐗辨担璺ㄦ暏鏉堟挸鍙嗘稉顓犳畱鐎涙顑佹稉鐬歞x閿涘奔绗夊妞炬叏閺€骞库偓浣芥祮閺佹澘鐡ч妴浣虹暆閸愭瑣鈧焦鏌婃晶?*閵?1.  **閸烆垯绔存潏鎾冲毉**閿涙碍娓剁紒鍫㈡畱鏉堟挸鍤箛鍛淬€忛弰顖欑娑撶嫬SON閺嶇厧绱￠惃鍕灙鐞?list)閵?2.  **閸掓銆冮崗鍐**閿涙艾鍨悰銊よ厬閻ㄥ嫭鐦℃稉顏勫帗缁辩娀鍏橀弰顖欑娑擃亜鐡ч崗?dict)閿涘矁顕氱€涙鍚€韫囧懘銆忛崠鍛儓娴犮儰绗呴柨顕嗙窗
    -   `"caption_id"`: (list of strings) 缂佸嫭鍨氱拠銉ょ皑娴犲墎娈戦幍鈧張澶屽濞堢數娈?*鐎涙顑佹稉鍙夌垼鐠囧棗鍨悰?*閿涘奔寮楅弽鐓庡斧閺嶈渹濞囬悽銊ㄧ翻閸忣櫙dx閵?
    -   `"title"`: (string) 鐠囥儰绨ㄦ禒鍓佹畱娑擃厽鏋冩稉濠氼暯閵嗗倸銇囩痪?0鐎涙绱濈粻鈧憰浣锋唉娴狅絾鐗宠箛鍐х皑娴犺绱濇俊鍌涙箒韫囧懓顩﹂敍灞藉讲娴犮儰姘︽禒锝嗙壋韫囧啴娈ｉ崥顐′繆閹垬鈧?
    -   `"summary_brief"`: (string) 鐎电顕氭禍瀣╂閻ㄥ嫮鐣濋惌顓熲偓鑽ょ波閵嗗倸婀幀鑽ょ波閺冭埖鐖ｅ▔銊や繆閹垰鍤径鍕剁礉閸楀厖绮犻崫顏冮嚋閻楀洦顔宨d娑擃厼绶遍崚鎷岊嚉娣団剝浼呴妴?
3.  **閺嶇厧绱＄粈杞扮伐**閿?
    -   鏉堟挸鍙? `{{'test_0': {{'caption': 'A閸滃瓓娑撳﹣绨℃稉鈧潏鍡氳惫閸楀氦濞囨潪顩?]'}}, 'test_1': {{'caption': 'A閸滃瓓瀵偓鏉烇箑澧犲鈧崗顒€娲痆2]'}}}}`
    -   鏉堟挸鍤? `[{{"caption_id": ["test_0", "test_1"], "title":"AB娑旀婧呴崢璇插彆閸?,"summary_brief": "A閸滃瓓娑撯偓閸氬奔绠绘潪?test_0娑擃厾娈慬0]閿涘绱濆鈧潪锕€澧犲鈧崗顒€娲敍鍧眅st_1娑擃厾娈慬2]閿?,}}]`
4.  **娑撱儲鐗搁幀?*閿涙岸娅庢禍鍡氱箹娑撶嫬SON閺嶇厧绱￠惃鍕灙鐞涖劌顦婚敍宀€绮风€甸€涚瑝鐟曚浇绶崙杞版崲娴ｆ洖鍙炬禒鏍掗柌濞库偓浣筋嚛閺勫簺鈧椒绮欑紒宥嗗灗娴犺缍嶉弮鐘插彠閺傚洤鐡ч妴?
5.  **鐠囶叀鈻?*閿涙碍澧嶉張澶庣翻閸戝搫鍞寸€圭懓绻€妞よ璐熸稉顓熸瀮閵?
6.  **閺堝鏅ラ幀?*閿涙俺顕崝鈥崇箑绾喕绻氭潏鎾冲毉閺勵垯绔存稉顏冨紬閺嶅吋婀侀弫鍫㈡畱JSON閺嶇厧绱￠妴鍌溾€樻穱婵婄翻閸戠儤褰侀崣濠勬畱id閸у洤婀潏鎾冲弳閻ㄥ埇nfo_dict娑擃叏绱濋弮鐘虫煀婢х偑鈧焦妫ゆ穱顔芥暭閵?

閻滄澘婀敍宀冾嚞婢跺嫮鎮婃禒銉ょ瑓 info_dict閿?{info_dict}
""".strip()


def load_json(path: str) -> Any:
    with open(get_long_path(path), "r", encoding="utf-8") as fr:
        return json.load(fr)


def dump_json(path: str, data: Any) -> None:
    os.makedirs(get_long_path(os.path.dirname(path)), exist_ok=True)
    with open(get_long_path(path), "w", encoding="utf-8") as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)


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


def normalize_s1_id(value: Any) -> str:
    return str(value or "").strip()


def numeric_sort_key(value: Any) -> Tuple[int, Any]:
    raw = str(value or "").strip()
    nums = []
    current = ""
    for ch in raw:
        if ch.isdigit():
            current += ch
        elif current:
            nums.append(current)
            current = ""
    if current:
        nums.append(current)
    if nums:
        return 0, int(nums[-1])
    return 1, raw


def init_openai_client(api_key: str, base_url: str) -> OpenAI:
    if not api_key:
        raise ValueError("missing API key")
    return OpenAI(api_key=api_key, base_url=base_url)


def get_prompt(info_dict: Dict[str, Dict[str, Any]]) -> str:
    return PROMPT_TEMPLATE.format(info_dict=info_dict)


def load_s1_info_map(s1_info_path: str) -> Dict[str, Dict[str, Any]]:
    raw = load_json(s1_info_path)
    if not isinstance(raw, list):
        raise TypeError(f"S1_info.json must be a list: {s1_info_path}")

    s1_info_map: Dict[str, Dict[str, Any]] = {}
    for item in raw:
        if not isinstance(item, dict):
            continue
        s1_id = normalize_s1_id(item.get("S1_id"))
        if not s1_id:
            continue
        s1_info_map[s1_id] = item
    return s1_info_map


def load_input_groups(input_path: str) -> List[Dict[str, Any]]:
    raw = load_json(input_path)
    if not isinstance(raw, dict):
        raise TypeError(f"input json must be a dict: {input_path}")

    items = raw.get("per_related_S4_group_result", [])
    if not isinstance(items, list):
        raise TypeError("per_related_S4_group_result must be a list")

    valid_items: List[Dict[str, Any]] = []
    for idx, item in enumerate(items):
        if not isinstance(item, dict):
            continue
        row = copy.deepcopy(item)
        if "related_group_index" not in row:
            row["related_group_index"] = idx
        valid_items.append(row)
    return valid_items


def map_summary_s1_for_prompt(batch_info: Dict[str, Dict[str, Any]]) -> Dict[str, Dict[str, Any]]:
    info_dict: Dict[str, Dict[str, Any]] = {}
    for s1_id, item in sorted(batch_info.items(), key=lambda x: numeric_sort_key(x[0])):
        keywords = item.get("summary_S1_keywords", {})
        if not isinstance(keywords, dict):
            keywords = {}

        info_dict[s1_id] = {
            "caption": item.get("summary_S1_caption", ""),
            "implicit_info": keywords.get("implicit_info", ""),
        }
    return info_dict


def build_batch_info_from_possible_s1_ids(
    possible_s1_ids: List[Any],
    s1_info_map: Dict[str, Dict[str, Any]],
) -> Tuple[Dict[str, Dict[str, Any]], List[str]]:
    batch_info: Dict[str, Dict[str, Any]] = {}
    missing_ids: List[str] = []

    for raw_id in possible_s1_ids:
        s1_id = normalize_s1_id(raw_id)
        if not s1_id:
            continue
        if s1_id not in s1_info_map:
            missing_ids.append(s1_id)
            continue
        batch_info[s1_id] = s1_info_map[s1_id]

    return batch_info, sorted(set(missing_ids), key=numeric_sort_key)


def decorate_relations(
    parsed_output: Any,
    batch_raw_info: Dict[str, Dict[str, Any]],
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
        from_caption: Dict[str, Any] = {}
        from_keywords: Dict[str, Any] = {}
        from_title_list: Dict[str, Any] = {}
        from_l2_brief_caption: Dict[str, Any] = {}
        from_l2_brief_caption_id: Dict[str, Any] = {}
        from_l2_id_map: Dict[str, Any] = {}

        for rid in raw_ids:
            s1_id = normalize_s1_id(rid)
            if not s1_id or s1_id not in batch_raw_info:
                continue

            normalized_ids.append(s1_id)
            raw_item = batch_raw_info[s1_id]
            from_caption[s1_id] = raw_item.get("summary_S1_caption", "")
            from_keywords[s1_id] = raw_item.get("summary_S1_keywords", {})
            from_title_list[s1_id] = raw_item.get("summary_S1_title_list", [])
            from_l2_brief_caption[s1_id] = raw_item.get("from_l2_brief_caption", {})
            from_l2_brief_caption_id[s1_id] = raw_item.get("from_l2_brief_caption_id", [])
            from_l2_id_map[s1_id] = raw_item.get("from_l2_id_map", {})

        normalized_ids = sorted(set(normalized_ids), key=numeric_sort_key)
        if len(normalized_ids) < 2:
            continue

        decorated.append(
            {
                "related_summary_S1_id_list": normalized_ids,
                "len_related_summary_S1_id_list": len(normalized_ids),
                "summary_S2_caption(tmp)": item.get("summary_brief", ""),
                "from_summary_S1_caption": from_caption,
                "from_summary_S1_keywords": from_keywords,
                "from_summary_S1_title_list": from_title_list,
                "from_l2_brief_caption": from_l2_brief_caption,
                "from_l2_brief_caption_id": from_l2_brief_caption_id,
                "from_l2_id_map": from_l2_id_map,
            }
        )

    return decorated


def process_group(task: Tuple[Any, ...], client: Optional[OpenAI]) -> Dict[str, Any]:
    group_index, input_group, batch_info, missing_ids, args_dict, save_path = task

    if os.path.exists(get_long_path(save_path)):
        return load_json(save_path)

    prompt_input = map_summary_s1_for_prompt(batch_info)
    prompt_input_str_len = len(str(prompt_input))
    prompt = ""
    raw_output: Optional[str] = None
    parsed_output: Any = []
    relation_output: List[Dict[str, Any]] = []
    llm_error: Optional[str] = None
    skip_due_to_prompt_too_long = False

    if prompt_input_str_len > args_dict["prompt_input_max_len"]:
        skip_due_to_prompt_too_long = True
        llm_error = (
            f"prompt_input too long: len(str(prompt_input))={prompt_input_str_len} > "
            f"threshold={args_dict['prompt_input_max_len']}"
        )
    elif not args_dict["disable_llm_grouping"]:
        prompt = get_prompt(prompt_input)
        print(f"prompt len={len(prompt)}")
        try:
            raw_output = call_llm(client, args_dict["model"], prompt)
            parsed_output = parse_llm_output(raw_output)
            relation_output = decorate_relations(parsed_output, batch_info)
        except Exception as exc:
            llm_error = str(exc)
            parsed_output = raw_output if raw_output is not None else ""

    out = {
        "related_summary_S1_id_list": parsed_output,
        "S1_relation": relation_output,
        "group_index": group_index,
        "group_size": len(batch_info),
        "group_total_caption_len": sum(len(str(x.get("summary_S1_caption", ""))) for x in batch_info.values()),
        "possible_related_S1_id_list": sorted(batch_info.keys(), key=numeric_sort_key),
        "missing_possible_related_S1_id_list": missing_ids,
        "source_related_S4_group_info": copy.deepcopy(input_group),
        "step10_step2_input_info_summary_S1_relation": {
            "input_path": args_dict["input_path"],
            "s1_info_path": args_dict["s1_info_path"],
            "group_index": group_index,
            "prompt_input": prompt_input,
            "prompt_input_str_len": prompt_input_str_len,
            "prompt_input_max_len": args_dict["prompt_input_max_len"],
            "prompt": prompt,
            "model": args_dict["model"],
            "batch_summary_S1_ids": sorted(batch_info.keys(), key=numeric_sort_key),
            "batch_summary_S1_info": copy.deepcopy(batch_info),
        },
        "raw_model_output": raw_output,
        "error": llm_error,
        "skip_due_to_prompt_too_long": skip_due_to_prompt_too_long,
        "use_s2_process": skip_due_to_prompt_too_long,
    }
    dump_json(save_path, out)
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="step10/step2: find related S1 groups inside each possible_related_S1_id_list")
    parser.add_argument(
        "--input-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step10_find_related_S1_based_on_S4\step1_find_possible_related_l2_based_on_related_S4_id\no_related_S4_group_merge\possible_related_S1_based_on_related_S4_id.json"
        ),
        help="Input json containing per_related_S4_group_result.",
    )
    parser.add_argument(
        "--s1-info-path",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step4_summary_S1_to_S2\step0_preprocess_S1\S1_info.json"
        ),
        help="Path to S1_info.json.",
    )
    parser.add_argument(
        "--save-dir",
        type=str,
        default=(
            r"causal_chain\test_v6\result\zhen_huan_zhuan_hierarchical_caption_Hiera_1027_3API_briefadaptlength_20251028"
            r"\step10_find_related_S1_based_on_S4\step2_find_related_S1\v4_short"
        ),
        help="Output directory.",
    )
    parser.add_argument("--model", type=str, default="claude-sonnet-4-6", help="LLM model name")
    parser.add_argument(
        "--prompt-input-max-len",
        type=int,
        default=12000,
        help="Skip LLM call when len(str(prompt_input)) exceeds this threshold.",
    )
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
    parser.add_argument("--pool-size", type=int, default=12, help="number of worker threads")
    parser.add_argument("--batch-limit", type=int, default=None, help="limit number of groups")
    parser.add_argument("--disable-llm-grouping", action="store_true", help="skip LLM processing")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    client: Optional[OpenAI] = None
    if not args.disable_llm_grouping:
        client = init_openai_client(args.api_key, args.base_url)

    input_groups = load_input_groups(args.input_path)
    if not input_groups:
        raise ValueError("no valid per_related_S4_group_result found in input")

    s1_info_map = load_s1_info_map(args.s1_info_path)
    if not s1_info_map:
        raise ValueError("no valid S1 info found in S1_info.json")

    if args.batch_limit is not None:
        input_groups = input_groups[: args.batch_limit]

    out_dir = os.path.join(args.save_dir, args.model)
    out_dir = get_long_path(out_dir)
    os.makedirs(out_dir, exist_ok=True)

    args_dict = {
        "input_path": args.input_path,
        "s1_info_path": args.s1_info_path,
        "model": args.model,
        "disable_llm_grouping": args.disable_llm_grouping,
        "prompt_input_max_len": args.prompt_input_max_len,
    }

    tasks: List[Tuple[Any, ...]] = []
    outputs: List[Dict[str, Any]] = []
    for idx, input_group in enumerate(input_groups):
        possible_s1_ids = input_group.get("possible_related_S1_id_list", [])
        if not isinstance(possible_s1_ids, list):
            possible_s1_ids = []

        batch_info, missing_ids = build_batch_info_from_possible_s1_ids(possible_s1_ids, s1_info_map)
        save_path = os.path.join(out_dir, f"group_{idx}.json")

        if os.path.exists(get_long_path(save_path)):
            outputs.append(load_json(save_path))
            continue

        tasks.append((idx, input_group, batch_info, missing_ids, args_dict, save_path))

    if tasks:
        print(f"len(tasks)={len(tasks)}")
        tasks = tasks[:5]
        worker = partial(process_group, client=client)
        with Pool(args.pool_size) as pool:
            outputs.extend(pool.map(worker, tasks))

    outputs = sorted(outputs, key=lambda x: x.get("group_index", 10**9))

    too_long_group_index_list = sorted(
        {
            item.get("group_index")
            for item in outputs
            if item.get("skip_due_to_prompt_too_long") is True and item.get("group_index") is not None
        }
    )
    too_long_path = os.path.join(out_dir, "too_long_use_s2_preocess.json")
    dump_json(
        too_long_path,
        {
            "too_long_group_index_list": too_long_group_index_list,
            "prompt_input_max_len": args.prompt_input_max_len,
            "count": len(too_long_group_index_list),
        },
    )

    print(f"done. total_groups={len(input_groups)} finished_groups={len(outputs)}")
    print(f"save_dir={out_dir}")
    print(f"too_long_use_s2_preocess_path={too_long_path}")


if __name__ == "__main__":
    main()
