import json
import os
import argparse
from multiprocessing.dummy import Pool
from collections import defaultdict
from openai import OpenAI


# def get_prompt(l2_brief_caption, background_related_id_list,background_related_reason, background_caption_dict):
#     """
#     鐢熸垚浜嬩欢娣卞害鍒嗘瀽鎻愮ず璇嶏紙浼樺寲鐗堬級
#     鍖呭惈澶氱淮搴︾殑Few-Shot绀轰緥鍜屼弗鏍肩殑鎬濈淮閾剧害鏉?
#     """
#     prompt = f'''
# # Role & Objective
# 浣犳槸涓€浣?*閫昏緫涓ュ瘑鐨勫彊浜嬩睛鎺?*銆?
# 浣犵殑浠诲姟鏄垎鏋愩€愬綋鍓嶄簨浠?(Caption)銆戯紝骞剁粨鍚堛€愯儗鏅嚎绱㈠簱 (Background List)銆戞挵鍐欏綋鍓嶄簨浠剁殑闅愬惈淇℃伅鍜屽叧閿墿浠躲€傚叾涓璻elated_background_id_list鏄渶鏈夊彲鑳藉拰Caption鐩稿叧鐨勮儗鏅嚎绱㈢殑鑳屾櫙id鍒楄〃锛宺elated_background_reason瑙ｉ噴浜嗚繖浜涜儗鏅嚎绱负浠€涔堝拰Caption鐩稿叧锛岃閲嶇偣鍏虫敞杩欎簺鑳屾櫙绾跨储銆?



# # Analysis Dimensions (鍒嗘瀽缁村害)


# 1. **Implicit Info (闅愬惈淇℃伅/娼滃彴璇?**
#    - **浠诲姟**锛氭彁鍙栤€滄病鏈夋槑璇翠絾鏄捐€屾槗瑙佲€濈殑淇℃伅銆傚寘鎷汉鐗╃殑鎬ф牸鐗瑰緛銆佹儏缁姸鎬併€佹湭琛ㄨ揪鐨勬剰鍥炬垨浜虹墿鍏崇郴锛屾垨鑰呰В閲娾€滀负浠€涔堣繖浠朵簨浼氬彂鐢燂紵鈥濇垨鈥滀负浠€涔堜細鏈夎繖涓姩浣滐紵鈥濄€?
#    - **瑙﹀彂鏉′欢**锛氬綋琛屼负鍙嶆槧浜嗕汉鐗╃殑蹇冪悊娲诲姩锛屾垨鑰呰儗鏅殫绀轰簡鏌愮瀵圭珛/鐖辨厱/闃磋皨鍏崇郴鏃躲€傛垨鑰呭綋Background鏄庣‘瑙ｉ噴浜咰aption涓涓虹殑璧峰洜銆佺洰鐨勬垨鍓嶆彁鏉′欢鏃躲€?
#    - **闄愬埗**锛氬鏋滄槸鏄捐€屾槗瑙佺殑浜嬪疄鎻忓啓锛屼笖涓庡叾浠栨儏鑺傛病鏈夐€昏緫鍏宠仈锛屾棤闇€鎻愬彇銆?
#    - **瀛楁暟**锛?0瀛椾互鍐呫€?
#    - **瑕佹眰**锛氶殣鍚俊鎭繀椤讳粠鑳屾櫙涓垎鏋愬緱鍑猴紝涓嶈兘鍑┖鎹忛€犮€?
#    - **鍙嶄緥**锛欳aption="A鍦ㄥ枬姘?锛孊ackground="A鏄竴涓潪甯告畫蹇嶇殑鏉€鎵?銆?> 姝ゆ椂 Implicit Info 蹇呴』涓虹┖锛屽洜涓哄枬姘翠綋鐜颁笉鍑烘畫蹇嶃€?

# 2. **Key Objects (鏍稿績鍏抽敭鐗?**
#    - **浠诲姟**锛氭彁鍙栧鍓ф儏鎺ㄥ姩銆佷汉鐗╀氦浜掓湁鐗╃悊鎰忎箟鐨勫叿浣撶墿浣撱€?
#    - **瑙﹀彂鏉′欢**锛氭儏鑺傚拰鏌愮墿浣撳瘑鍒囩浉鍏炽€?
#    - **闄愬埗**锛氬繀椤绘槸鍚嶈瘝銆傛帓闄よ儗鏅楗扮墿锛堝鈥滃ぉ绌衡€濄€佲€滃湴鏉库€濓級銆傚鏋滄病鏈夊叧閿墿浣擄紝杩斿洖绌哄垪琛?`[]`銆傚彧闇€瑕佸己璋冩渶鍏抽敭鐨勭墿浣擄紝涓嶈秴杩?涓€傚鏋滀笉瀛樺湪瀵规儏鑺傜壒鍒叧閿殑鐗╀綋锛屽垯鏃犻渶鎻愬彇銆?

# # Few-Shot Examples (鎬濈淮閾剧ず鑼?

# ## 绀轰緥 1锛氳儗鏅笌浜嬩欢寮虹浉鍏?(鎻愬彇鎴愬姛)
# **Input:**
# - Caption: "浼氳涓婏紝鏉庢槑榛橀粯鎶婅嚜宸辩殑鍜栧暋鎹㈢粰浜嗗紶鎬伙紝鎶婅嚜宸遍偅鏉病鍔ㄨ繃鐨勬嬁浜嗗洖鏉ャ€?
# - Background List: ["鏉庢槑鍠滄鍠濊尪", "鏉庢槑姝ｅ湪鏋佸姏璁ㄥソ寮犳€讳互姹傚崌鑱?, "寮犳€诲垰鎵嶆姳鎬ㄥ挅鍟″噳浜?]
# **Output Logic:**
# {{
#     "implicit_info": "鏉庢槑閫氳繃鎹㈢儹鍜栧暋鐨勭粏寰妇鍔ㄦ潵璁ㄥソ寮犳€伙紝鏈熸湜鑾峰緱鏅嬪崌鏈轰細銆?,
#     "key_objects": ["鍜栧暋"]
# }}

# ## 绀轰緥 2锛氳儗鏅槸骞叉壈椤?(蹇呴』蹇界暐) -> 閲嶇偣鍙傝€?
# **Input:**
# - Caption: "灏忕帇鍧愬湪闀挎涓婂彂鍛嗭紝鐪嬬潃澶╃┖銆?
# - Background List: ["灏忕帇鏄ㄥぉ鍒氫腑浜嗕簲鐧句竾褰╃エ", "灏忕帇寰堣鍘屽悆棣欒彍", "闀挎鏄孩鑹茬殑"]
# **Output Logic:**
# {{
#     "implicit_info": "灏忕帇鍙兘姝ｅ湪娑堝寲涓鐨勫法澶у枩鎮︼紝鎴栧浜庢煇绉嶈尗鐒剁姸鎬併€?, 
#     "key_objects": []
# }}
# *(瑙ｉ噴锛氳櫧鐒惰儗鏅湁鈥滆鍘岄鑿溾€濓紝浣嗗拰鍙戝憜鏃犲叧锛屽繀椤诲墧闄ゃ€備腑褰╃エ鍙兘瀵艰嚧鍙戝憜锛屾晠淇濈暀鍦ㄩ殣鍚俊鎭腑銆?*

# ## 绀轰緥 3锛氶儴鍒嗚儗鏅浉鍏?(绮惧噯鎻愬彇)
# **Input:**
# - Caption: "渚︽帰鎴翠笂鎵嬪锛屾崱璧蜂簡鍦颁笂鐨勭儫澶淬€?
# - Background List: ["渚︽帰鏄ㄥぉ鍜屽瀛愬惖鏋朵簡", "杩欐槸涓€涓鐑熺殑瀵嗗鏉€浜虹幇鍦?, "姝昏€呬笉鍚哥儫"]
# **Output Logic:**
# {{
#     "implicit_info": "鍦ㄧ鐑熶笖姝昏€呬笉鍚哥儫鐨勭幇鍦哄彂鐜扮儫澶达紝杩欐槸鎸囧悜鍑舵墜鐨勫叧閿瘉鐗┿€?,
#     "key_objects": [ "鐑熷ご"]
# }}
# *(瑙ｉ噴锛氬拷鐣モ€滃拰濡诲瓙鍚垫灦鈥濊繖涓€鑳屾櫙锛屽洜涓哄畠涓嶅奖鍝嶆崱鐑熷ご杩欎釜鍔ㄤ綔鐨勯€昏緫)*

# # Current Inputs (寰呭鐞?
# **Caption (褰撳墠浜嬩欢)**: "{l2_brief_caption}"
# **Background List (鑳屾櫙绾跨储搴?**: {background_caption_dict}
# **Related Background ID List (鐩稿叧鑳屾櫙绾跨储id鍒楄〃)**: {background_related_id_list}
# **Related Background Reason (鐩稿叧鑳屾櫙绾跨储鍘熷洜)**: {background_related_reason}

# # Output Format Requirements
# 1.  鐩存帴杈撳嚭涓€涓?JSON 瀛楀吀 (Dict)锛屼笉鏄痩ist!!!!!!
# 2.  涓嶈鍖呭惈 Markdown 鏍囪銆?
# 3.  閿悕蹇呴』涓猴細 `"implicit_info"`, `"key_objects"`銆?
# 寮€濮嬭緭鍑猴細
# '''
#     return prompt

def get_prompt(l2_brief_caption, background_related_id_list, background_related_reason, background_caption_dict):
    """
    鐢熸垚浜嬩欢娣卞害鍒嗘瀽鎻愮ず璇嶏紙浼樺寲鐗堬級
    鍖呭惈澶氱淮搴︾殑Few-Shot绀轰緥鍜屼弗鏍肩殑鎬濈淮閾剧害鏉?
    鏂板缁村害锛氫簨浠跺叧鑱旓紙鍥犳灉/浼忕瑪锛?
    """
    prompt = f'''
# Role & Objective
浣犳槸涓€浣?*閫昏緫涓ュ瘑鐨勫彊浜嬩睛鎺?*銆?
浣犵殑浠诲姟鏄垎鏋愩€愬綋鍓嶄簨浠?(Caption)銆戯紝骞剁粨鍚堛€愯儗鏅嚎绱㈠簱 (Background List)銆戞挵鍐欏綋鍓嶄簨浠剁殑闅愬惈淇℃伅銆佸叧閿墿浠朵互鍙婁簨浠堕棿鐨勯€昏緫鍏宠仈銆?
鍏朵腑 related_background_id_list 鏄渶鏈夊彲鑳藉拰 Caption 鐩稿叧鐨勮儗鏅嚎绱㈢殑鑳屾櫙 id 鍒楄〃锛宺elated_background_reason 瑙ｉ噴浜嗚繖浜涜儗鏅嚎绱负浠€涔堝拰 Caption 鐩稿叧锛岃閲嶇偣鍏虫敞杩欎簺鑳屾櫙绾跨储銆?

# Analysis Dimensions (鍒嗘瀽缁村害)

1. **Implicit Info (闅愬惈淇℃伅/娼滃彴璇?**
   - **浠诲姟**锛氭彁鍙栤€滄病鏈夋槑璇翠絾鏄捐€屾槗瑙佲€濈殑淇℃伅銆備晶閲嶄簬**浜虹墿蹇冪悊銆佹儏缁姸鎬併€佹湭琛ㄨ揪鐨勬剰鍥?*鎴栦汉鐗╂€ф牸渚у啓銆?
   - **瑙﹀彂鏉′欢**锛氬綋琛屼负鍙嶆槧浜嗕汉鐗╃殑蹇冪悊娲诲姩锛屾垨鑰呰儗鏅殫绀轰簡鏌愮瀵圭珛/鐖辨厱/闃磋皨鍏崇郴鏃躲€?
   - **闄愬埗**锛氬繀椤讳粠鑳屾櫙涓垎鏋愬緱鍑猴紝涓嶈兘鍑┖鎹忛€犮€傚鏋滄槸鏄捐€屾槗瑙佺殑浜嬪疄鎻忓啓涓旀棤娣辨剰锛屾棤闇€鎻愬彇銆?
   - **瀛楁暟**锛?0瀛椾互鍐呫€?

2. **Key Objects (鏍稿績鍏抽敭鐗?**
   - **浠诲姟**锛氭彁鍙栧鍓ф儏鎺ㄥ姩銆佷汉鐗╀氦浜掓湁鐗╃悊鎰忎箟鐨勫叿浣撶墿浣撱€?
   - **瑙﹀彂鏉′欢**锛氭儏鑺傚拰鏌愮墿浣撳瘑鍒囩浉鍏筹紙濡傝瘉鐗┿€佸嚩鍣ㄣ€佷紶瀹跺疂銆佷簰鍔ㄧ墿鍝侊級銆?
   - **闄愬埗**锛氬繀椤绘槸鍚嶈瘝銆傛帓闄よ儗鏅楗扮墿銆傚鏋滄病鏈夊叧閿墿浣擄紝杩斿洖绌哄垪琛?`[]`銆?

3. **Event Correlations (浜嬩欢鍏宠仈)**
   - **浠诲姟**锛氭槑纭寚鍑恒€愬綋鍓嶄簨浠躲€戜笌鍏朵粬銆愯儗鏅俊鎭€戜箣闂寸殑**缁撴瀯鎬ч€昏緫鍏崇郴**銆?
   - **鍏虫敞鐐?*锛堝寘鎷絾涓嶉檺浜庡涓嬶級锛?
     - **鍘熷洜 (Reason)**锛氳儗鏅腑鐨勬煇浜嬪鑷翠簡褰撳墠浜嬩欢鐨勫彂鐢熴€?
     - **缁撴灉 (Result)**锛氬綋鍓嶄簨浠舵槸瀵硅儗鏅腑鏌愪簨鐨勫洖搴旀垨鐩存帴鍚庢灉銆?
     - **浼忕瑪 (Foreshadowing)**锛氬綋鍓嶄簨浠剁粨鍚堣儗鏅紝鏆楃ず浜嗘湭鏉ョ殑鍓ф儏璧板悜鎴栨彮绀轰簡鏌愮闅愬柣銆?
     - **浜虹墿蹇冪悊 (Psychologic)**锛氬綋鍓嶄簨浠惰〃鐜颁簡浜虹墿鐨勫績鐞嗗彉鍖栵紝鏆楃ず浜嗗仛鏌愪簨鐨勮涓哄姩鏈恒€?
   - **鏍煎紡**锛氬瓧绗︿覆銆傞渶鎸囨槑鍏崇郴绫诲瀷銆備緥濡傦細"鍘熷洜锛氬洜涓鸿儗鏅腑鎻愬埌A鍙椾激锛屾墍浠ュ鑷村綋鍓岮璧拌矾璺涜剼銆? 鎴?"浼忕瑪锛氭澶勬彁鍒扮殑鏋紝鏆楃ず浜嗗悗缁殑澶嶄粐銆?
   - **闄愬埗**锛氬鏋滄病鏈夋槑鏄剧殑寮哄洜鏋滄垨浼忕瑪鍏崇郴锛岃杩斿洖绌哄瓧绗︿覆 ""銆?

# Note (娉ㄦ剰浜嬮」)
纭繚鎾板啓鐨勪俊鎭拰background鎻忚堪鍜屼簨浠舵弿杩扮浉绗︼紝濡傛灉涓嶇‘瀹氭煇浜涙帹鏂槸鍚︽纭紝闇€瑕佹敞鏄庘€滀笉纭畾姝ゆ帹璁烘槸鍚︽纭€濄€?

# Few-Shot Examples (鎬濈淮閾剧ず鑼?

## 绀轰緥 1锛氳儗鏅笌浜嬩欢寮虹浉鍏?(鎻愬彇鎴愬姛)
**Input:**
- Caption: "浼氳涓婏紝鏉庢槑榛橀粯鎶婅嚜宸辩殑鍜栧暋鎹㈢粰浜嗗紶鎬伙紝鎶婅嚜宸遍偅鏉病鍔ㄨ繃鐨勬嬁浜嗗洖鏉ャ€?
- Background List: ["鏉庢槑鍠滄鍠濊尪", "鏉庢槑姝ｅ湪鏋佸姏璁ㄥソ寮犳€讳互姹傚崌鑱?, "寮犳€诲垰鎵嶆姳鎬ㄥ挅鍟″噳浜?]
**Output Logic:**
{{
    "implicit_info": "鏉庢槑閫氳繃鎹㈢儹鍜栧暋鐨勭粏寰妇鍔ㄦ潵璁ㄥソ寮犳€伙紝鏈熸湜鑾峰緱鏅嬪崌鏈轰細銆?,
    "key_objects": ["鍜栧暋"],
    "event_correlations": "鍘熷洜/缁撴灉锛氬洜涓鸿儗鏅腑寮犳€绘姳鎬ㄥ挅鍟″噳浜嗭紝鐩存帴瀵艰嚧浜嗘潕鏄庢崲鍜栧暋杩欎竴琛屼负銆?
}}

## 绀轰緥 2锛氳儗鏅槸骞叉壈椤?(蹇呴』蹇界暐) -> 閲嶇偣鍙傝€?
**Input:**
- Caption: "灏忕帇鍧愬湪闀挎涓婂彂鍛嗭紝鐪嬬潃澶╃┖銆?
- Background List: ["灏忕帇鏄ㄥぉ鍒氫腑浜嗕簲鐧句竾褰╃エ", "灏忕帇寰堣鍘屽悆棣欒彍", "闀挎鏄孩鑹茬殑"]
**Output Logic:**
{{
    "implicit_info": "灏忕帇鍙兘姝ｅ湪娑堝寲涓鐨勫法澶у枩鎮︼紝鎴栧浜庢煇绉嶈尗鐒剁姸鎬併€?,
    "key_objects": [],
    "event_correlations": "鍘熷洜锛氬皬鐜嬩腑褰╃エ鐨勮儗鏅槸瀵艰嚧浠栨鍒诲彂鍛嗙殑鍘熷洜銆?
}}
*(瑙ｉ噴锛氳櫧鐒惰儗鏅湁鈥滆鍘岄鑿溾€濓紝浣嗗拰鍙戝憜鏃犲叧銆備腑褰╃エ鏄彂鍛嗙殑鍘熷洜锛屾晠鍦ㄥ叧鑱斾腑鎸囧嚭銆?*

## 绀轰緥 3锛氫紡绗斾笌鎺ㄧ悊 (绮惧噯鎻愬彇)
**Input:**
- Caption: "渚︽帰鎴翠笂鎵嬪锛屾崱璧蜂簡鍦颁笂鐨勭儫澶淬€?
- Background List: ["渚︽帰鏄ㄥぉ鍜屽瀛愬惖鏋朵簡", "杩欐槸涓€涓鐑熺殑瀵嗗鏉€浜虹幇鍦?, "姝昏€呬笉鍚哥儫"]
**Output Logic:**
{{
    "implicit_info": "渚︽帰鍙戠幇浜嗙幇鍦虹殑寮傚父鐐癸紝鎺ㄦ柇鍑烘湁澶栦汉杩涘叆銆?,
    "key_objects": ["鐑熷ご"],
    "event_correlations": "浼忕瑪锛氱粨鍚堟鑰呬笉鍚哥儫鐨勮儗鏅紝鐑熷ご鐨勫嚭鐜版槸鎻ず鍑舵墜韬唤鐨勫叧閿紡绗斻€?
}}

# Current Inputs (寰呭鐞?
**Caption (褰撳墠浜嬩欢)**: "{l2_brief_caption}"
**Background List (鑳屾櫙绾跨储搴?**: {background_caption_dict}
**Related Background ID List (鐩稿叧鑳屾櫙绾跨储id鍒楄〃)**: {background_related_id_list}
**Related Background Reason (鐩稿叧鑳屾櫙绾跨储鍘熷洜)**: {background_related_reason}

# Output Format Requirements
1.  鐩存帴杈撳嚭涓€涓?JSON 瀛楀吀 (Dict)锛屼笉鏄痩ist!!!!!!
2.  涓嶈鍖呭惈 Markdown 鏍囪 (濡?```json)銆?
3.  閿悕蹇呴』涓猴細 `"implicit_info"`, `"key_objects"`, `"event_correlations"`銆?
寮€濮嬭緭鍑猴細
'''
    return prompt


def chat_gpt_gemini(client, model_name, question, strip_mode_1=False, strip_mode_2=False):
    """璋冪敤API骞跺鐞嗚繑鍥炵粨鏋?""
    content = [{"type": "text", "text": question}]
    response = client.chat.completions.create(
        model=model_name,
        messages=[{"role": "user", "content": content}]
    )
    r = response.choices[0].message.content
    
    # # 娓呯悊杈撳嚭鏍煎紡
    # if '</think>' in r: 
    #     r=r.split('</think>')[-1]
    r=r.replace('\n','')
    r=r.replace('`','')
    r=r.replace('json','')
    # if strip_mode_2:
    #     r1=r.split('}')
    #     r='}'.join(r1[:-1])+'}'
    #     r1=r.split('{')
    #     r='{'+'{'.join(r1[1:])
    # elif strip_mode_1:
    #     r1=r.split(']')
    #     r=']'.join(r1[:-1])+']'
    #     r1=r.split('[')
    #     r='['+'['.join(r1[1:])
    return r


def process(inp):
    """澶勭悊鍗曚釜浜嬩欢鎵规"""
    l2_brief_caption, background_related_id_list, background_related_reason, background_caption_dict,background_id_list,data0, save_path, model, client, tag, input_dir = inp
    if os.path.exists(save_path):
        return

    
        
    question0 = get_prompt(l2_brief_caption, background_related_id_list,background_related_reason, background_caption_dict)
    print(f'澶勭悊鏂囦欢: {os.path.basename(save_path)}, 鎻愮ず璇嶉暱搴? {len(question0)}')
    # question0 = get_prompt(caption_l2, l4_background_list)
    # print(f'澶勭悊鏂囦欢: {os.path.basename(save_path)}, 鎻愮ず璇嶉暱搴? {len(question0)}')
    output = chat_gpt_gemini(client, model, question0, strip_mode_1=True)
    try:
        try:
            ans = json.loads(output)
        except:
            ans = eval(output)
            
    except:
        ans = output

    data={}
    data['l2_brief_caption'] = l2_brief_caption
    data['l2_brief_implicit_info'] = ans
    data['l2_brief_related_background_info']=data0['l2_brief_related_background_info']
    data['l2_brief_implicit_info_input_info'] = {
        'promt': get_prompt(" ", " ","",""),
        'related_background_id_list': background_related_id_list,
        'related_background_reason': background_related_reason,
        'background_caption':background_caption_dict,
        'background_id_list':background_id_list,
        'background_tag': tag,
        'illustration':'related_background_id_list: 鍜宭2 caption鏈夊叧鐨刡ackground caption id鍒楄〃锛宐ackground_related_reason: 姣忎釜background caption id瀵瑰簲鐨勭浉鍏冲師鍥狅紝background_caption: 鎵€鏈塨ackground caption锛宐ackground_tag锛氫娇鐢ㄥ摢涓骇鍒殑background caption'
    }
    
    os.makedirs(os.path.dirname(save_path), exist_ok=True)
    with open(save_path, 'w', encoding='utf-8') as fw:
        json.dump(data, fw, ensure_ascii=False, indent=4)

def get_long_path(path):
    """灏嗚矾寰勮浆鎹负Windows闀胯矾寰勬牸寮忥紙娣诲姞\\?\鍓嶇紑锛?""
    # 杞崲涓虹粷瀵硅矾寰?
    abs_path = os.path.abspath(path)
    # 娣诲姞闀胯矾寰勫墠缂€锛堜粎瀵筗indows鏈夋晥锛?
    if os.name == 'nt':  # 鍙湪Windows绯荤粺搴旂敤
        return f'\\\\?\\{abs_path}'
    return abs_path  # 闈濿indows绯荤粺鐩存帴杩斿洖缁濆璺緞

def main():
        # 瑙ｆ瀽鍛戒护琛屽弬鏁帮紝涓庢壒澶勭悊鏂囦欢鍙傛暟瀵瑰簲
    # 浠?.bat 鏂囦欢涓彁鍙栫殑鍊间綔涓洪粯璁ゅ€?
    # 閲嶈鎻愮ず锛氬皢API瀵嗛挜纭紪鐮佸埌浠ｇ爜涓瓨鍦ㄥ畨鍏ㄩ闄┿€?
    # 鏇村ソ鐨勫仛娉曟槸浣跨敤鐜鍙橀噺鎴栧畨鍏ㄧ殑閰嶇疆鏂囦欢銆?
    parser = argparse.ArgumentParser(description='浜嬩欢鍒嗘瀽瑙ｆ瀽鍣?)
    parser.add_argument('--api-key', 
                        default='', 
                        help='OpenAI API瀵嗛挜')
    
    parser.add_argument('--input_dir', 
                        default=r'causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step2_implicit_info\step1_extract_related_info_from_background\v1_2_refine\l3\claude-3-7-sonnet-20250219', 
                        help='杈撳叆鏂囦欢鐩綍')
    # parser.add_argument('--l2_brief_path', 
    #                     default=r'causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l2_brief.json', 
    #                     help='杈撳叆鏂囦欢鐩綍')
    # parser.add_argument('--l3_detail_path', 
    #                     default=r'causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l3_detail.json', 
    #                     help='L3绾ц儗鏅俊鎭枃浠惰矾寰?)
    # parser.add_argument('--l4_detail_path', 
    #                     default=r'causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step1_data_process\l4_detail.json', 
    #                     help='L4绾ц儗鏅俊鎭枃浠惰矾寰?)

    parser.add_argument('--output-dir', 
                        default=r'causal_chain\test_v6\result\ren_shi_jian_hierarchical_caption_Hiera_1023_3API_briefadaptlength_20251025\step2_implicit_info\step2_summary_implicit_info\v1_allbg', 
                        help='杈撳嚭缁撴灉鐩綍')
    
    # parser.add_argument('--tag', 
    #                     default='l3', 
    #                     help='浣跨敤鍝釜level浣滀负鑳屾櫙淇℃伅锛屽彲閫塴3鎴杔4')

    parser.add_argument('--base-url', 
                        default='https://api.pumpkinaigc.online/v1/', 
                        help='API鍩虹鍦板潃')

    parser.add_argument('--model', 
                        default='gemini-3-pro-preview', 
                        # default='claude-3-7-sonnet-20250219', 
                        help='浣跨敤鐨勬ā鍨嬪悕绉?)

    parser.add_argument('--max-workers', 
                        type=int, default=20, 
                        help='鏈€澶ц繘绋嬫暟')
    
    args = parser.parse_args()

    # 鍒濆鍖栧鎴风
    client = OpenAI(
        api_key=args.api_key,
        base_url=args.base_url
    )

    # 鍒涘缓杈撳嚭鐩綍
    input_dir=get_long_path(args.input_dir)
    i=os.listdir(input_dir)[0]
    input_path=os.path.join(input_dir,i)
    with open(input_path,'r',encoding='utf-8') as fr: 
        data=json.load(fr)
    tag=data['l2_brief_related_background_info_input_info']['background_tag']
    args.output_dir=os.path.join(args.output_dir,tag,args.model)
    args.output_dir=get_long_path(args.output_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    # 鍔犺浇L3鑳屾櫙鏁版嵁
    # with open(args.l3_detail_path, 'r', encoding='utf-8') as fr:
    #     data_l3 = json.load(fr)
    # with open(args.l4_detail_path, 'r', encoding='utf-8') as fr:
    #     data_l4 = json.load(fr)

    # 鍑嗗鎵瑰鐞嗕换鍔?
    batch = []
    batch2 = []
    
    
        
    # with open(args.l2_brief_path, 'r', encoding='utf-8') as fr:
    #     data_l2 = json.load(fr)
    # for k,caption_l2 in data_l2.items():
    #     if '_' in k: 
    #         a0='_'
    #     elif '^^' in k: 
    #         a0='^^'
        
    #     l4_id = k.split(a0)[0].split('-')[-1]
    #     # l3_id = k.split(a0)[1].split('-')[-1]
        
    #     l4_background_list = {}
    #     l4_background_id_list = []
    #     l3_background_list = {}
    #     l3_background_id_list = []
        
    #     # 鏀堕泦鑳屾櫙淇℃伅
    #     for i in range(1, -2, -1):
    #         c = int(l4_id) - i
    #         if c >= 0:
    #             if '-' in k.split(a0)[0]:
    #                 cur_l4_id='L4-'+str(c)
    #             if cur_l4_id not in data_l4:continue
    #             l4_background_list[cur_l4_id]=data_l4[cur_l4_id]
    #             # l4_background_list.append(data_l4[cur_l4_id])
    #             l4_background_id_list.append(cur_l4_id)
    #             for k3,caption_l3 in data_l3.items():
    #                 cur_l4_id_2=k3.split(a0)[0].split('-')[-1]
    #                 if  int(cur_l4_id_2)== c:
    #                     l3_background_list[k3]=caption_l3
    #                     l3_background_id_list.append(k3)
    # input_dir=get_long_path(args.input_dir)
    for i in os.listdir(input_dir): 
        input_path=os.path.join(input_dir,i)
        with open(input_path,'r',encoding='utf-8') as fr: 
            data=json.load(fr)
        l2_brief_caption=data['l2_brief_caption']
        l2_brief_related_background_info=data['l2_brief_related_background_info']
        background_related_id_list=[]
        background_related_reason=defaultdict(list)
        for l in l2_brief_related_background_info:
            if l['background_caption']!='':
                background_related_id_list.append(l['background_id'])
                background_related_reason[l['background_id']].append(l['related_info'])
        background_related_id_list=list(set(background_related_id_list))
        l2_brief_related_input_info=data['l2_brief_related_background_info_input_info']
        if tag == 'l3': 
            background_caption_dict=l2_brief_related_input_info['l3_detail_background']
            background_id_list=l2_brief_related_input_info['l3_background_id_list']
        elif tag == 'l4': 
            background_caption_dict=l2_brief_related_input_info['l4_detail_background']
            background_id_list=l2_brief_related_input_info['l4_background_id_list']

        save_path = os.path.join(args.output_dir, i)
        # 鎵撳寘鍙傛暟锛堝寘鍚玞lient鍜岄厤缃弬鏁帮級
        task = (l2_brief_caption, background_related_id_list, background_related_reason, background_caption_dict,background_id_list,data, save_path, 
                args.model, client, tag, args.input_dir)
        batch2.append(task)
        
        if not os.path.exists(save_path):
            batch.append(task)

    print(f'鎬讳换鍔℃暟: {len(batch2)}, 寰呭鐞? {len(batch)}')
    
    # 澶氳繘绋嬪鐞?
    with Pool(args.max_workers) as p:
        p.map(process, batch)
    # for b in batch: 
    #     process(b)


if __name__ == '__main__':
    main()