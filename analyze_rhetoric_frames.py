from __future__ import annotations

from collections import Counter, defaultdict
import csv
import json
import math
import re
import statistics
from pathlib import Path
from typing import Any

# ========================= 配置 =========================
INPUT_CLEANED_FILE = Path("cleaned_answers.jsonl")
OUTPUT_DIR = Path("rhetoric_analysis_output")
HIGH_VOTE_THRESHOLD = 50
TOP_EXAMPLES_PER_FRAME = 3
EXAMPLE_MAX_LEN = 220

# 句子边界：保留逗号和冒号，避免把复句过度切碎。
SENTENCE_SPLIT_PATTERN = re.compile(r"(?<=[。！？；!?;])\s*|[\r\n]+")

# 只清理比较明确的文末推广/致谢语。不要用 DOTALL 从正文中间一路删到结尾。
TRAILER_STRIP_PATTERNS = [
    re.compile(r"(?:图片文案均来源于网络|本文图文源于网络)[^。！？\n]*(?:[。！？]|$)"),
    re.compile(r"感谢你在这么多回答中[^。！？\n]*(?:[。！？]|$)"),
    re.compile(r"感谢阅读，欢迎关注[^。！？\n]*(?:[。！？]|$)"),
    re.compile(r"欢迎关注我[^。！？\n]*(?:[。！？]|$)"),
    re.compile(r"我是\s*@[^\n。！？]*(?:[。！？]|$)"),
]

# 否定/弱化语境：这是规则过滤，不是完整中文否定范围分析。
NEGATION_PREFIX = re.compile(
    r"(?:并非|并不是|不是|不曾|并未|未必|不一定|不见得|谈不上|不能说|不算|无需|不需要|不缺乏|并不|没有|没|未|不)$"
)

# ========================= 三大修辞框架 =========================
# 重要：这些仍是“操作性识别规则”，不是对真实心理特征的测量。
RHETORIC_FRAMES: dict[str, dict[str, Any]] = {
    "缺陷式描述": {
    "desc": "给对象赋予负面人格、性格、认知或习惯性行为属性（贴标签、人格贬损）",
    "keywords": {
        # 1. 情绪与心理脆弱类
        "情绪化", "玻璃心", "暴躁", "易怒", "偏激", "敏感", "脆弱", "阴暗",
        "扭曲", "变态", "病态", "心理阴暗", "怨天尤人", "无病呻吟", "矫情",
        "多疑", "神经质", "歇斯底里", "焦虑狂", "被害妄想", "负能量",

        # 2. 认知与智商贬损类
        "愚蠢", "无知", "短视", "狭隘", "偏执", "盲目", "盲目自信", "二极管",
        "弱智", "蠢货", "脑残", "智障", "傻逼", "傻X", "低能", "浅薄", "无脑",
        "认知低下", "井底之蛙", "没脑子", "缺心眼", "一根筋", "死脑筋", "不可理喻",
        "逻辑感人", "智商堪忧", "盲从", "被洗脑", "韭菜思维", "奴性",

        # 3. 傲慢与自我中心类
        "固执", "傲慢", "自以为是", "刚愎自用", "自大", "顽固", "狂妄", "目中无人",
        "好为人师", "爹味", "油腻", "普信", "普信男", "普信女", "自恋", "狂躁",
        "懂王", "颐指气使", "高高在上", "不可一世", "独断专行", "狂妄自大",

        # 4. 道德与品行缺陷类
        "自私", "虚伪", "双标", "虚荣", "嫉妒", "仇富", "恶毒", "阴险", "狡诈",
        "卑鄙", "无耻", "下作", "贪婪", "吝啬", "小气", "势利", "拜金", "白眼狼",
        "忘恩负义", "见利忘义", "两面三刀", "当面一套背后一套", "表里不一", "精致利己",
        "冷血", "麻木", "缺乏同情心", "圣母", "圣母婊", "绿茶", "心机", "算计",

        # 5. 社交与沟通恶习类
        "爱抬杠", "习惯性反驳", "杠精", "喷子", "键盘侠", "浮躁", "冲动", "极端",
        "刻薄", "尖酸", "嘴碎", "爱说教", "爱甩锅", "推卸责任", "爱慕虚荣", "爱占便宜",
        "喜欢站队", "爱扣帽子", "爱贴标签", "人身攻击", "阴阳怪气", "挑刺", "吹毛求疵",

        # 6. 网络黑话与群体标签类
        "巨婴", "精神股东", "废物", "垃圾", "败类", "奇葩", "小丑", "乐子人",
        "舔狗", "沸羊羊", "妈宝", "妈宝男", "田园女权", "拳师", "精日", "精美",
        "恨国党", "五毛", "小粉红", "理中客", "骑墙派", "引战狗", "带节奏", "云玩家"
    },
    "patterns": [
        # 1. 程度词/本质词 + 明确负面性格/认知属性
        r"(?:很|太|极其|非常|特别|格外|相当|天生|骨子里|性格上|本质上|简直|真是|实在).{0,3}(?:情绪化|固执|傲慢|自大|偏执|狭隘|暴躁|易怒|敏感|玻璃心|自私|虚伪|愚蠢|无知|盲目|冲动|顽固|极端|双标|浮躁|短视|矫情|恶毒|刻薄|浅薄|幼稚|扭曲|阴暗|油腻|爹味|普信)",

        # 2. 习惯性/高频负面行为标签（动不动就... / 总爱...）
        r"(?:爱|喜欢|习惯性|动不动就?|张口就?|总爱|整天|天天|老是|只会|就会|擅长).{0,3}(?:抬杠|反驳|否定|说教|指点|抱怨|甩锅|推卸|骂人|攻击|贴标签|扣帽子|发脾气|发火|站队|炫耀|吹牛|阴阳怪气|挑刺|道德绑架|卖惨|装逼|带节奏|引战|杠)",

        # 3. 明确贬义身份/人格定性（就是个... / 典型的...）
        r"(?:就是|就是个|典型的|妥妥的|纯粹的|纯纯的|标准的|活脱脱的|十足的).{0,3}(?:杠精|巨婴|二极管|喷子|键盘侠|精神股东|弱智|蠢货|傻逼|废物|脑残|奇葩|小丑|舔狗|妈宝|白眼狼|圣母|绿茶|双标狗|理中客|懂王|井底之蛙)",

        # 4. 认知/思维/三观/智商/情商 直接贬损句式
        r"(?:脑子|智商|情商|三观|认知|格局|眼界|心胸|素质|修养|逻辑).{0,3}(?:有问题|有病|进水|被门夹|堪忧|低下|狭隘|扭曲|畸形|残缺|不正常|感人|欠费|掉线|糊涂|清奇)",

        # 5. “充满/满身/一脸 + 负面特质” 句式
        r"(?:充满|满身|一身|满嘴|满脑子|浑身上下).{0,3}(?:爹味|负能量|戾气|偏见|恶意|算计|铜臭|虚伪|傲慢|油腻|酸臭|奴性)",

        # 6. 反问/否定式人格贬损（缺乏... / 毫无... / 一点...都没有）
        r"(?:缺乏|毫无|没有半点|一点都没有|丝毫没有).{0,3}(?:同情心|同理心|共情能力|逻辑|常识|底线|格局|教养|素质|脑子|自知之明)",

        # 7. “你这种人 / 像你这样的人” 群体/人格归类攻击
        r"(?:你这种|像你这样|你们这种).{0,4}(?:人|东西|货色|性格|心态|思维|思想)",
    ]
},
    "赤字式描述": {
    "desc": "明确宣告某种认知能力、信息输入、情绪控制或社会规范配置的缺失（降维审判、能力剥夺）",
    # 严格遵循：只收录自带“缺失/无能”语义的完整动宾短语或固定成语，剔除中性裸词
    "keywords": {
        # 1. 逻辑与思维能力赤字
        "缺乏逻辑", "没有逻辑", "不讲逻辑", "逻辑混乱", "逻辑缺失", "毫无逻辑",
        "缺乏独立思考", "没有独立思考", "缺少独立思考", "不会独立思考", "丧失独立思考",
        "缺乏判断力", "没有判断力", "没有辨别能力", "缺乏辨别能力", "没有分辨能力",
        "缺乏思辨能力", "没有思辨能力", "缺乏深度思考", "抓不住重点", "划错重点",
        "分不清主次", "搞不清状况", "拎不清", "没有主见", "缺乏主见", "毫无主见",

        # 2. 信息、常识与认知视野赤字
        "缺乏常识", "没有常识", "常识匮乏", "毫无常识", "缺乏基本常识",
        "信息茧房", "信息滞后", "信息闭塞", "严重脱节", "脱离实际", "脱离现实",
        "缺乏阅历", "阅历太浅", "见识短浅", "眼界狭隘", "格局太小", "没有格局",
        "认知有限", "认知受限", "认知匮乏", "知识盲区", "知识储备不足", "书读得太少",
        "不了解真相", "不了解情况", "一无所知", "一窍不通", "不学无术", "孤陋寡闻",

        # 3. 社会规范、边界与共情赤字
        "缺乏边界感", "没有边界感", "毫无边界感", "不懂边界", "越界",
        "缺乏共情能力", "没有共情能力", "缺乏同理心", "没有同理心", "毫无同理心",
        "缺乏自知之明", "没有自知之明", "毫无自知之明", "不自量力",
        "缺乏敬畏", "没有敬畏心", "毫无敬畏之心", "缺乏底线", "没有底线", "毫无底线",
        "缺乏教养", "没有教养", "缺乏素质", "没有素质", "缺乏公德心", "没有责任感",
        "缺乏契约精神", "没有契约精神", "缺乏规则意识", "没有规则意识",

        # 4. 沟通理解与情绪自控赤字
        "听不懂人话", "看不懂人话", "理解能力差", "理解能力有限", "阅读理解有问题",
        "无法沟通", "难以沟通", "不可沟通", "缺乏沟通能力", "不会说话",
        "缺乏耐心", "没有耐心", "缺乏自制力", "没有自控力", "控制不住情绪",
        "缺乏反思", "不懂反思", "不会自省", "毫无自省能力", "不知悔改"
    },
    "patterns": [
        # 1. 显性匮乏动词 + 认知/信息/规范宾语（扩展名词覆盖面）
        r"(?:缺乏|缺少|缺失|匮乏|欠缺|丧失|失去|丢掉).{0,6}(?:逻辑|思考能力|独立思考|思辨能力|信息|常识|认知|判断力|判断能力|辨别力|分辨力|理性|理智|耐心|共情|同理心|边界感|敬畏|自省|反思|证据|依据|视角|格局|眼界|阅历|见识|能力|主见|底线|原则|教养|素质|责任感|契约精神|规则意识|自制力)",

        # 2. 没有/毫无/一点都没 + 能力或规范配置
        r"(?:没有|毫无|没半点|一点都没有|丝毫没有).{0,6}(?:逻辑|独立思考|判断力|思考能力|思辨能力|理解能力|阅读理解|自知之明|边界感|共情能力|同理心|底线|原则|敬畏|常识|主见|辨别力|格局|眼界|阅历|教养|素质|契约精神|自控力|诚意)",

        # 3. 能力/认知动作剥夺（不会/不能/无法/不懂/懒得/拒绝 + 认知或社交动作）
        r"(?:不会|不能|无法|不懂|不懂得|难以|不愿|拒绝|懒得|学不会|没学会).{0,4}(?:思考|独立思考|推理|求证|核实|查证|反思|自省|换位思考|共情|理解|沟通|倾听|学习|接受|承认|区分|分清|分辨|权衡|控制情绪|尊重|克制|复盘)",

        # 4. 认知盲区与理解障碍动词（意识不到 / 看不清 / 听不懂 / 抓不住）
        r"(?:意识不到|认识不到|认知不到|察觉不到|看不到|看不清|看不明白|看不透|看不懂|听不懂|理解不了|消化不了|分不清|分不明白|搞不清|搞不明白|弄不清|抓不住重点|划错重点|拎不清)",

        # 5. “连...都（不/没）...” 阶梯式降维剥夺句式（极强的赤字审判感）
        # 例：“连基本的常识都没有”、“连人话都听不懂”、“连最起码的边界感都不懂”
        r"连.{0,8}(?:常识|逻辑|重点|主次|人话|边界感|同理心|底线|原则|是非|黑白|真假|好坏|因果|事实|规则|礼貌|尊重).{0,4}(?:都|也)(?:不|没|无)",

        # 6. 认知/知识/能力“不足/有限/低下/滞后/脱节” 评估句式
        # 例：“阅读理解能力有限”、“知识储备严重不足”、“信息严重滞后”
        r"(?:理解能力|思考能力|认知|知识储备|信息|阅历|见识|视野|能力|逻辑|表达能力).{0,4}(?:有限|不足|不够|太浅|低下|太差|堪忧|滞后|脱节|闭塞|残缺|为零|负数)",

        # 7. “脱离/活在...里” 信息与现实赤字隐喻
        # 例：“脱离实际”、“活在信息茧房里”、“活在自己的世界里”
        r"(?:脱离|脱节于).{0,3}(?:实际|现实|时代|群众|生活|事实)|活在.{0,4}(?:信息茧房|自己的世界|幻想|梦里|过去)",
    ]
},
    "越界式描述": {
    "desc": "指出判断中的范畴错位、局部推全局、因果混淆或认识论越权（外行充内行、强行定义）",
    "keywords": {
        # 1. 局部推全局 / 样本越界类
        "以偏概全", "盲人摸象", "一叶障目", "管中窥豹", "断章取义", "孤证不立",
        "拿个例当普遍", "把个例当规律", "把经验当规律", "幸存者偏差", "身边即世界",
        "拿特例当常态", "一概而论", "一竿子打翻一船人", "放大局部", "以点代面",

        # 2. 认识论越权 / 外行指导内行类
        "不懂装懂", "一知半解", "半瓶子醋", "半瓶水响叮当", "外行指导内行",
        "跨界指导", "指手画脚", "强行科普", "强行解释", "妄下结论", "武断",
        "自封权威", "代表所有人", "替别人做主", "越俎代庖", "擅自代表",
        "越无知越自信", "达克效应", "门外汉", "云评测", "纸上谈兵",

        # 3. 逻辑与范畴错位类（偷换/混淆/倒置）
        "偷换概念", "因果倒置", "本末倒置", "强词夺理", "诡辩", "滑坡谬误",
        "非黑即白", "非此即彼", "双重标准", "混为一谈", "相提并论", "张冠李戴",
        "抛开事实", "抛开剂量谈毒性", "抛开背景", "脱离语境", "刻舟求剑",
        "把立场当事实", "把情绪当逻辑", "把相关性当因果", "把观点当事实",
        "把手段当目的", "把偏见当真理", "把想象当证据", "拿无知当个性",

        # 4. 过度归因 / 强行升华类
        "过度解读", "上纲上线", "无限拔高", "强行升华", "强行关联", "牵强附会",
        "捕风捉影", "脑补过度", "自我感动", "预设立场", "先射箭后画靶"
    },
    "patterns": [
        # 1. 收紧范畴混淆构式：把 [主观/局部/表面 A] 当成 [客观/全局/本质 B]
        r"(?:把|将|拿)(?:个人经验|自身经验|身边事|个例|个别现象|特例|局部|立场|情绪|态度|感受|感觉|猜测|脑补|想象|偏见|利益|输赢|相关性|相关关系|身份|学历|财富|权力|结果|表象|手段|观点|愿望|弱|强).{0,5}(?:当成|当作|等同于|视为|混为一谈|看作|直接当|硬说成)(?:普遍规律|普遍事实|客观事实|铁证|证据|真相|因果|因果关系|逻辑|科学|能力|道德|整体|全部|本质|必然|必然规律|普遍结论|事实|真理|标准|善|恶|目的)",

        # 2. 功能越位/替代构式：用 [非理性/局部工具] 代替/压倒 [理性/核心标准]
        r"(?:用|靠|凭|以|拿).{1,8}(?:情绪|立场|态度|感受|经验|感觉|想象|脑补|偏见|输赢|利益|个例|嗓门|情怀).{0,4}(?:代替|取代|决定|支配|压倒|掩盖|衡量|否定|推翻|证明).{0,8}(?:逻辑|事实|理性|思考|真相|道理|科学|数据|规律|一切)?",

        # 3. 局部替代全局（单向视角过滤）：只看/只讲 A，不看/无视 B
        r"(?:只看|只讲|只听|只信|只顾|光看|只盯着|片面强调).{1,12}(?:不看|不讲|不听|不信|不管|无视|忽略|闭口不谈|避而不谈).{1,12}",

        # 4. 越……越……的认识论倒挂结构（能力与自信/话语权成反比）
        r"越.{1,4}(?:无知|愚蠢|不懂|外行|没本事|不了解|浅薄|弱|穷|低).{0,3}越.{1,4}(?:自信|狂|傲慢|爱说教|好为人师|喜欢指点|爱管|爱抬杠|敢说|能装|理直气壮)",

        # 5. 资格越权 / 外行指导内行构式（自己都没搞懂 + 却指导/评价别人）
        r"(?:自己都|自身都|连自己都).{0,6}(?:不懂|不明白|没搞懂|没弄清|一知半解|一塌糊涂).{0,6}(?:还|却|就|居然|竟然).{0,4}(?:教|指点|评价|教育|指导|科普|点评|定义)",

        # 6. “抛开/脱离/无视 + 前提条件” 语境剥离指控
        # 例：“抛开事实不谈”、“脱离时代背景谈问题”、“无视前提条件瞎扯”
        r"(?:抛开|脱离|无视|忽略|不谈).{1,8}(?:事实|前提|条件|语境|背景|剂量|成本|代价|概率|现实|历史).{0,4}(?:不谈|谈|讲|说|下结论|分析|评价)",

        # 7. “拿/用 + 极小样本 + 代表/定义 + 整体” 样本越界构式
        # 例：“拿一两个例子代表所有人”、“用几个个例否定整体”
        r"(?:拿|用|凭).{1,8}(?:个例|特例|个别|一两个|几个人|少数|局部|片面).{0,4}(?:代表|概括|否定|定义|推翻|代表所有|代表全部|说明一切)",

        # 8. “少/别/不要 + 替别人/代表大家” 话语权越界指控
        # 例：“别随便代表所有人”、“少替别人做决定”、“谁给你的权利定义...”
        r"(?:别|不要|少|凭什么|谁允许你).{0,4}(?:代表|替|帮).{0,6}(?:所有人|大家|别人|我们|群众|群体).{0,4}(?:发声|表态|做决定|下定义|原谅|同意)"
    ]
},
}

COMPILED_FRAMES = {
    name: {
        "keywords": sorted(cfg["keywords"], key=len, reverse=True),
        "patterns": [re.compile(p) for p in cfg["patterns"]],
    }
    for name, cfg in RHETORIC_FRAMES.items()
}
FRAME_NAMES = list(RHETORIC_FRAMES)


def safe_int(value: Any, default: int | None = None) -> int | None:
    try:
        if value is None or value == "":
            return default
        return int(float(value))
    except (TypeError, ValueError, OverflowError):
        return default


def clean_text(value: Any) -> str:
    return value if isinstance(value, str) else ""


def strip_promo_trailer(text: str) -> str:
    cleaned = text
    for pat in TRAILER_STRIP_PATTERNS:
        cleaned = pat.sub("", cleaned)
    return cleaned.strip()


def split_sentences(text: str) -> list[str]:
    core = strip_promo_trailer(text)
    return [s.strip() for s in SENTENCE_SPLIT_PATTERN.split(core) if s.strip()]


def is_negated(sentence: str, start: int) -> bool:
    """检查命中位置前的短距离否定词；仅为启发式过滤，结果需抽样复核。"""
    prefix = sentence[max(0, start - 10):start]
    return bool(NEGATION_PREFIX.search(prefix))


def sentence_frame_match(sentence: str, frame_name: str) -> tuple[bool, list[str], list[str], list[str]]:
    """返回是否命中、命中词、命中正则编号、被否定过滤的线索。"""
    cfg = COMPILED_FRAMES[frame_name]
    matched_terms: list[str] = []
    matched_patterns: list[str] = []
    negated_candidates: list[str] = []

    for kw in cfg["keywords"]:
        start = 0
        while True:
            idx = sentence.find(kw, start)
            if idx < 0:
                break
            if is_negated(sentence, idx):
                negated_candidates.append(f"KW:{kw}")
            else:
                matched_terms.append(kw)
            start = idx + max(1, len(kw))

    for i, pattern in enumerate(cfg["patterns"], start=1):
        for match in pattern.finditer(sentence):
            if is_negated(sentence, match.start()):
                negated_candidates.append(f"RE:{i}:{match.group(0)}")
            else:
                matched_patterns.append(f"RE{i}:{match.group(0)}")

    return bool(matched_terms or matched_patterns), matched_terms, matched_patterns, negated_candidates


def analyze_record(text: str) -> dict[str, Any]:
    sentences = split_sentences(text)
    hits = {name: 0 for name in FRAME_NAMES}
    matched_sentences: dict[str, list[str]] = {name: [] for name in FRAME_NAMES}
    negated_audit: list[dict[str, str]] = []
    sentence_audit: list[dict[str, str]] = []

    for sent_idx, sentence in enumerate(sentences, start=1):
        for frame_name in FRAME_NAMES:
            matched, terms, patterns, negated = sentence_frame_match(sentence, frame_name)
            if matched:
                hits[frame_name] += 1  # 每种框架每个句子最多计一次
                matched_sentences[frame_name].append(sentence)
                sentence_audit.append({
                    "frame": frame_name,
                    "sentence_index": str(sent_idx),
                    "sentence": sentence,
                    "matched_keywords": ";".join(terms),
                    "matched_patterns": " | ".join(patterns),
                })
            for item in negated:
                negated_audit.append({
                    "frame": frame_name,
                    "sentence_index": str(sent_idx),
                    "sentence": sentence,
                    "suppressed_candidate": item,
                })

    total_sentences = len(sentences)
    total_hit_sentences = sum(hits.values())
    return {
        "frame_hits": hits,
        "matched_sentences": matched_sentences,
        "total_sentences": total_sentences,
        "total_hit_sentences": total_hit_sentences,
        "rhetoric_density": total_hit_sentences / total_sentences if total_sentences else 0.0,
        "sentence_audit": sentence_audit,
        "negated_audit": negated_audit,
    }


def extract_frame_example(matched_sentences: list[str], max_len: int = EXAMPLE_MAX_LEN) -> str:
    """只从已经命中的句子中抽取；不再使用全文开头兜底。"""
    if not matched_sentences:
        return "[未找到直接命中句]"
    # 优先选较短且信息相对完整的命中句，避免超长句截断过多。
    sentence = min(matched_sentences, key=lambda s: (len(s) > max_len, abs(min(len(s), max_len) - 120)))
    if len(sentence) > max_len:
        return sentence[:max_len] + "……[原句截断]"
    return sentence


def rank_data(values: list[float]) -> list[float]:
    n = len(values)
    indexed = sorted(enumerate(values), key=lambda x: x[1])
    ranks = [0.0] * n
    i = 0
    while i < n:
        j = i
        while j + 1 < n and indexed[j + 1][1] == indexed[i][1]:
            j += 1
        avg_rank = (i + j) / 2.0 + 1.0
        for k in range(i, j + 1):
            ranks[indexed[k][0]] = avg_rank
        i = j + 1
    return ranks


def spearman_corr(x: list[float], y: list[float]) -> float | None:
    if len(x) < 3 or len(x) != len(y):
        return None
    rx, ry = rank_data(x), rank_data(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = sum((a - mx) ** 2 for a in rx)
    den_y = sum((b - my) ** 2 for b in ry)
    return num / math.sqrt(den_x * den_y) if den_x and den_y else None


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    if len(ordered) == 1:
        return float(ordered[0])
    pos = (len(ordered) - 1) * p
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return float(ordered[lo])
    return float(ordered[lo] + (ordered[hi] - ordered[lo]) * (pos - lo))


def mean_or_none(values: list[float]) -> float | None:
    return statistics.mean(values) if values else None


def median_or_none(values: list[float]) -> float | None:
    return statistics.median(values) if values else None


def fmt(value: float | None, digits: int = 1) -> str:
    return "NA" if value is None else f"{value:.{digits}f}"


def compute_pair_stats(n: int, a_set: set[str], b_set: set[str]) -> dict[str, float | int | None]:
    a = len(a_set & b_set)
    b = len(a_set - b_set)
    c = len(b_set - a_set)
    d = n - (a + b + c)
    den = math.sqrt((a + b) * (c + d) * (a + c) * (b + d))
    phi = (a * d - b * c) / den if den else None
    p_a = len(a_set) / n if n else 0.0
    p_b = len(b_set) / n if n else 0.0
    p_ab = a / n if n else 0.0
    lift = p_ab / (p_a * p_b) if p_a and p_b else None
    return {
        "co_occur": a,
        "phi": phi,
        "lift": lift,
        "p_b_given_a": a / len(a_set) if a_set else None,
        "p_a_given_b": a / len(b_set) if b_set else None,
        "n_a": len(a_set),
        "n_b": len(b_set),
    }


def comment_vote_ratio(rec: dict[str, Any]) -> float | None:
    comments = safe_int(rec.get("comment_count"))
    votes = safe_int(rec.get("voteup_count"))
    if comments is None or votes is None:
        return None
    return comments / (votes + 1)


def group_metrics(recs: list[dict[str, Any]]) -> dict[str, Any]:
    votes = [float(r["_voteup"]) for r in recs if r["_voteup"] is not None]
    ratios = [float(r["_comment_vote_ratio"]) for r in recs if r["_comment_vote_ratio"] is not None]
    n = len(recs)
    high_rate = sum(v >= HIGH_VOTE_THRESHOLD for v in votes) / len(votes) if votes else None
    return {
        "count": n,
        "mean_votes": mean_or_none(votes),
        "median_votes": median_or_none(votes),
        "p75_votes": percentile(votes, 0.75),
        "p90_votes": percentile(votes, 0.90),
        "high_vote_rate": high_rate,
        "mean_comment_vote_ratio": mean_or_none(ratios),
    }


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def load_records(path: Path) -> tuple[list[dict[str, Any]], dict[str, int]]:
    records: list[dict[str, Any]] = []
    audit = Counter()
    with path.open("r", encoding="utf-8") as f:
        for line_no, line in enumerate(f, start=1):
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
            except json.JSONDecodeError:
                audit["bad_json"] += 1
                continue
            if not isinstance(rec, dict):
                audit["non_object_json"] += 1
                continue
            if rec.get("bucket") != "valid_human":
                continue
            if not clean_text(rec.get("content_text")):
                audit["missing_content_text"] += 1
                continue
            rec["_line_no"] = line_no
            rec["_voteup"] = safe_int(rec.get("voteup_count"))
            rec["_comment_count"] = safe_int(rec.get("comment_count"))
            rec["_comment_vote_ratio"] = comment_vote_ratio(rec)
            if rec["_voteup"] is None:
                audit["missing_or_invalid_voteup"] += 1
            if rec["_comment_count"] is None:
                audit["missing_or_invalid_comment_count"] += 1
            records.append(rec)
    return records, dict(audit)


def main() -> None:
    if not INPUT_CLEANED_FILE.exists():
        raise FileNotFoundError(
            f"找不到输入文件：{INPUT_CLEANED_FILE.resolve()}\n"
            "请把 cleaned_answers.jsonl 放在脚本同目录，或修改 INPUT_CLEANED_FILE。"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    records, load_audit = load_records(INPUT_CLEANED_FILE)
    n = len(records)
    if n == 0:
        print("没有读取到 bucket == 'valid_human' 且正文非空的记录。")
        return

    frame_doc_sets: dict[str, set[str]] = {name: set() for name in FRAME_NAMES}
    frame_records: dict[str, list[dict[str, Any]]] = {name: [] for name in FRAME_NAMES}
    combo_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    dominant_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    sentence_audit_rows: list[dict[str, Any]] = []
    negated_audit_rows: list[dict[str, Any]] = []
    record_metric_rows: list[dict[str, Any]] = []

    for index, rec in enumerate(records, start=1):
        text = clean_text(rec.get("content_text"))
        result = analyze_record(text)
        rec["_analysis"] = result
        rec["_id"] = str(rec.get("id") or f"line_{rec['_line_no']}")

        for row in result["sentence_audit"]:
            sentence_audit_rows.append({"answer_id": rec["_id"], "voteup_count": rec["_voteup"], **row})
        for row in result["negated_audit"]:
            negated_audit_rows.append({"answer_id": rec["_id"], "voteup_count": rec["_voteup"], **row})

        active_frames = [name for name in FRAME_NAMES if result["frame_hits"][name] > 0]
        for name in active_frames:
            frame_doc_sets[name].add(rec["_id"])
            frame_records[name].append(rec)

        # 8种组合统一按固定框架顺序生成，避免字典顺序造成组合标签不稳定。
        combo_key = " + ".join(active_frames) if active_frames else "未命中三种显性修辞框架"
        combo_groups[combo_key].append(rec)

        if not active_frames:
            dom_key = "无显性修辞框架"
        else:
            max_hits = max(result["frame_hits"].values())
            top_frames = [k for k, v in result["frame_hits"].items() if v == max_hits and v > 0]
            dom_key = f"主导:{top_frames[0]}" if len(top_frames) == 1 else "多框架并列主导"
        dominant_groups[dom_key].append(rec)

        row = {
            "answer_id": rec["_id"],
            "voteup_count": rec["_voteup"],
            "comment_count": rec["_comment_count"],
            "comment_vote_ratio": rec["_comment_vote_ratio"],
            "total_sentences": result["total_sentences"],
            "total_hit_sentences": result["total_hit_sentences"],
            "rhetoric_density": result["rhetoric_density"],
            "combo": combo_key,
            "dominant_frame": dom_key,
        }
        for name in FRAME_NAMES:
            row[f"hits_{name}"] = result["frame_hits"][name]
            row[f"present_{name}"] = int(result["frame_hits"][name] > 0)
            row[f"density_{name}"] = (
                result["frame_hits"][name] / result["total_sentences"]
                if result["total_sentences"] else 0.0
            )
        record_metric_rows.append(row)

    # ========================= 控制台报告 =========================
    print("=" * 96)
    print(f"输入文件: {INPUT_CLEANED_FILE.resolve()}")
    print(f"有效分析回答: {n} 条")
    print(f"读取审计: {load_audit or '无异常'}")

    print("\n【一、三大修辞模式总体出现比例与互动表现】")
    for name in FRAME_NAMES:
        recs = frame_records[name]
        m = group_metrics(recs)
        hit_counts = [r["_analysis"]["frame_hits"][name] for r in records]
        hit_density = [
            (r["_analysis"]["frame_hits"][name] / r["_analysis"]["total_sentences"])
            if r["_analysis"]["total_sentences"] else 0.0
            for r in records
        ]
        presence = [1 if x > 0 else 0 for x in hit_counts]
        votes = [float(r["_voteup"] or 0) for r in records]
        rho_count = spearman_corr(hit_counts, votes)
        rho_density = spearman_corr(hit_density, votes)
        rho_presence = spearman_corr(presence, votes)
        print(
            f"  - {name}: {m['count']}条 ({m['count']/n:.1%}) | 均赞 {fmt(m['mean_votes'])} | "
            f"中位赞 {fmt(m['median_votes'])} | P75 {fmt(m['p75_votes'])} | P90 {fmt(m['p90_votes'])} | "
            f"高赞率 {fmt((m['high_vote_rate'] or 0)*100, 1)}% | "
            f"评论/赞同比 {fmt(m['mean_comment_vote_ratio'], 3)} | "
            f"命中句数rho {fmt(rho_count, 4)} | 密度rho {fmt(rho_density, 4)} | 是否命中rho {fmt(rho_presence, 4)}"
        )

    print("\n【二、8种互斥/混合修辞组合分布】")
    # 固定生成所有8种理论组合，包括样本数为0的组合。
    for mask in range(8):
        active = [FRAME_NAMES[i] for i in range(3) if mask & (1 << i)]
        key = " + ".join(active) if active else "未命中三种显性修辞框架"
        recs = combo_groups.get(key, [])
        m = group_metrics(recs)
        print(
            f"  - {key:<34}: {m['count']:4d}条 ({m['count']/n:5.1%}) | "
            f"均赞 {fmt(m['mean_votes'])} | 中位赞 {fmt(m['median_votes'])} | "
            f"P75 {fmt(m['p75_votes'])} | P90 {fmt(m['p90_votes'])} | "
            f"评论/赞同比 {fmt(m['mean_comment_vote_ratio'], 3)}"
        )

    print("\n【三、三大修辞模式两两共现关系】")
    pairs = [(FRAME_NAMES[0], FRAME_NAMES[1]), (FRAME_NAMES[0], FRAME_NAMES[2]), (FRAME_NAMES[1], FRAME_NAMES[2])]
    pair_rows = []
    for f1, f2 in pairs:
        st = compute_pair_stats(n, frame_doc_sets[f1], frame_doc_sets[f2])
        pair_rows.append({"frame_a": f1, "frame_b": f2, **st})
        print(
            f"  - {f1} <-> {f2} | 共现 {st['co_occur']}篇 | "
            f"Phi={fmt(st['phi'], 3)} | Lift={fmt(st['lift'], 3)} | "
            f"P({f2}|{f1})={fmt(st['p_b_given_a']*100 if st['p_b_given_a'] is not None else None, 1)}% | "
            f"P({f1}|{f2})={fmt(st['p_a_given_b']*100 if st['p_a_given_b'] is not None else None, 1)}%"
        )

    print("\n【四、主导修辞结构与赞同数对比】")
    for dom_key, recs in sorted(dominant_groups.items(), key=lambda x: len(x[1]), reverse=True):
        m = group_metrics(recs)
        print(
            f"  - {dom_key:<22}: {m['count']:4d}条 ({m['count']/n:5.1%}) | "
            f"均赞 {fmt(m['mean_votes'])} | 中位赞 {fmt(m['median_votes'])} | "
            f"P75 {fmt(m['p75_votes'])} | P90 {fmt(m['p90_votes'])}"
        )

    print("\n【五、各修辞模式高赞命中句（仅展示真正命中规则的句子）】")
    for name in FRAME_NAMES:
        # 按赞同数降序；同赞时优先较短命中句。去重同一回答内重复句。
        ranked = sorted(
            frame_records[name],
            key=lambda r: (r["_voteup"] if r["_voteup"] is not None else -1),
            reverse=True,
        )
        print(f"  [{name}]")
        shown = 0
        seen: set[tuple[str, str]] = set()
        for rec in ranked:
            sentences = rec["_analysis"]["matched_sentences"][name]
            if not sentences:
                continue
            ex = extract_frame_example(sentences)
            dedupe_key = (rec["_id"], ex)
            if dedupe_key in seen:
                continue
            seen.add(dedupe_key)
            print(f"    * ({rec['_voteup'] if rec['_voteup'] is not None else 'NA'}赞 | ID:{rec['_id']}) {ex}")
            shown += 1
            if shown >= TOP_EXAMPLES_PER_FRAME:
                break
        if shown == 0:
            print("    * [没有可展示的直接命中句]")

    print("\n【六、规则命中审计】")
    print(f"  逐句有效命中记录: {len(sentence_audit_rows)}")
    print(f"  被否定语境过滤的候选: {len(negated_audit_rows)}")
    print("  注意：否定语境过滤是启发式规则，仍可能误删或漏删，需检查输出CSV。")

    # ========================= 文件输出 =========================
    write_csv(
        OUTPUT_DIR / "rhetoric_sentence_audit.csv",
        sentence_audit_rows,
        ["answer_id", "voteup_count", "frame", "sentence_index", "sentence", "matched_keywords", "matched_patterns"],
    )
    write_csv(
        OUTPUT_DIR / "rhetoric_negation_audit.csv",
        negated_audit_rows,
        ["answer_id", "voteup_count", "frame", "sentence_index", "sentence", "suppressed_candidate"],
    )
    metric_fields = [
        "answer_id", "voteup_count", "comment_count", "comment_vote_ratio",
        "total_sentences", "total_hit_sentences", "rhetoric_density", "combo", "dominant_frame",
    ]
    for name in FRAME_NAMES:
        metric_fields.extend([f"hits_{name}", f"present_{name}", f"density_{name}"])
    write_csv(OUTPUT_DIR / "rhetoric_record_metrics.csv", record_metric_rows, metric_fields)
    write_csv(
        OUTPUT_DIR / "rhetoric_pair_stats.csv",
        pair_rows,
        ["frame_a", "frame_b", "co_occur", "phi", "lift", "p_b_given_a", "p_a_given_b", "n_a", "n_b"],
    )

    # 替换原脚本中 summary = { ... } 这一段
    summary = {
        "input_file": str(INPUT_CLEANED_FILE),
        "valid_records_analyzed": n,
        "load_audit": load_audit,
        "frame_counts": {name: len(frame_records[name]) for name in FRAME_NAMES},
        "frame_metrics": {name: group_metrics(frame_records[name]) for name in FRAME_NAMES},
        "combo_counts": {key: len(value) for key, value in combo_groups.items()},
        "combo_metrics": {key: group_metrics(value) for key, value in combo_groups.items()},
        "dominant_metrics": {
            dom_key: group_metrics(recs)
            for dom_key, recs in sorted(dominant_groups.items(), key=lambda x: len(x[1]), reverse=True)
        },
        "sentence_audit_rows": len(sentence_audit_rows),
        "negated_candidates_filtered": len(negated_audit_rows),
        "notes": [
            "valid_human沿用输入文件bucket字段名，不代表已验证为真人。",
            "每个框架每个句子最多计一次；命中句数不是关键词出现次数。",
            "评论/赞同比 = comment_count / (voteup_count + 1)，不是直接测量争议。",
            "修辞密度 = 该回答命中句数之和 / 总句数；不同框架命中同一句时会分别计入。",
            "规则与否定过滤均为启发式识别，需结合审计CSV人工复核。",
        ],
    }
    (OUTPUT_DIR / "rhetoric_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                                      encoding="utf-8")

    print("\n【七、输出文件】")
    for name in [
        "rhetoric_sentence_audit.csv",
        "rhetoric_negation_audit.csv",
        "rhetoric_record_metrics.csv",
        "rhetoric_pair_stats.csv",
        "rhetoric_summary.json",
    ]:
        print(f"  - {OUTPUT_DIR / name}")
    print("=" * 96)


if __name__ == "__main__":
    main()
