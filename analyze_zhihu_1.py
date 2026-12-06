from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
import math
import re
import statistics
import jieba

# ================= 配置区 =================
INPUT_FILE = "zhihu_answers_1898622496787404078.jsonl"
OUTPUT_CLEANED_FILE = "cleaned_answers.jsonl"
OUTPUT_GEMINI_PAYLOAD = "gemini_analysis_payload.json"
OUTPUT_RESIDUAL_FILE = "unclassified_residual.jsonl"  # 双层真残差导出文件
AUDIT_DUP_FILE = "audit_duplicates.txt"
AUDIT_SLOP_FILE = "audit_ai_slop.txt"

HIGH_VOTE_THRESHOLD = 50       # 高赞回答阈值
MIN_AUTHOR_FREQ = 3            # Log-Odds 特征词最小独立答主数过滤
PRIOR_STRENGTH = 500.0         # Monroe 先验平滑强度 alpha_0
PER_DOC_TERM_CAP = 2           # Log-Odds 单篇回答内词频上限截断
# ==========================================

# 1. 知乎语境高频复合词典（防止 jieba 切碎）
CUSTOM_WORDS = [
    "二极管", "达克效应", "信息茧房", "独立思考", "幸存者偏差", "基本盘",
    "宏大叙事", "情绪价值", "非黑即白", "逻辑闭环", "草台班子", "巨婴",
    "共情能力", "换位思考", "延迟满足", "沉没成本", "路径依赖", "既得利益",
    "杠精", "归因偏差", "自洽", "底层逻辑", "认知失调", "乌合之众",
    "刻板印象", "双标", "容错率", "信息差", "降维打击", "奶头乐",
    "对号入座", "情绪稳定", "边界感", "同理心", "认知偏差", "思维定式",
    "习惯性反驳", "尼安德特人", "二元对立", "盲目自信", "人身攻击",
    "好为人师", "固步自封", "听不懂人话", "听不懂", "看不清", "拎不清",
    "想当然", "自以为是", "一叶障目", "井底之蛙", "夏虫不可语冰",
    "屁股决定脑袋", "情绪化", "玻璃心", "受害者心理", "道德绑架",
    # 残差审计补充复合词
    "思维固化", "人车分离", "错了不认", "照书念经", "绝对对立面", "歌功颂德",
]

# 2. 知乎立场站队实体词 + 谐音黑话指代词库
SLANG_GEOPOLITICS = {
    "中国", "乌克兰", "俄罗斯", "俄乌", "以色列", "巴勒斯坦", "巴以", "加沙", "哈马斯",
    "美国", "日本", "核废水", "核污水", "欧美", "西方", "民族", "爱国", "恨国", "公知", "战狼", "牢A",
    # 谐音与阵营黑话
    "黄鹅", "乌贼", "小粉红", "粉红", "殖人", "神神", "兔友", "精美", "精日",
    "润人", "高华", "昂撒", "犹太", "鱿鱼", "大毛", "二毛", "漂亮国", "东大",
    "蛙蛙", "湾湾", "台独", "反贼", "目田", "自由派", "建制派", "皇汉", "敌我不分", "神友",
    # 残差审计补充键政/时政黑话与靶点
    "曹县", "中饿", "品客", "赢学", "赢学家", "境外势力", "莱猪", "老中",
    "美帝", "日韩", "胡锡进", "张维为", "普京", "金正恩",
}

SLANG_BRANDS = {
    "华为", "小米", "苹果", "遥遥领先", "性价比", "特斯拉", "比亚迪", "蔚来", "理想", "鸿蒙", "品牌",
    # 谐音与数码汽车黑话
    "菊花", "菊厂", "牢厂", "海军", "花粉", "猴米", "粗粮", "猴王", "米粉",
    "果粉", "果蛆", "库克", "雷军", "余承东", "大嘴", "迪子", "水军", "买办", "智商税",
}

SLANG_PUBLIC_HEALTH = {
    "疫情", "口罩", "封控", "放开", "疫苗", "核酸", "后遗症", "中医", "西医", "转基因",
    # 谐音与争议黑话
    "共存派", "清零派", "防疫爱好者", "躺平派", "大白", "羊了", "二阳", "莲花清瘟", "中药",
}

SLANG_FANDOM_GENDER = {
    "原神", "米哈游", "二游", "饭圈", "粉圈", "肖战", "彩礼", "女权", "田园女权",
    # 谐音与亚文化/性别黑话
    "原批", "米卫兵", "米孝子", "仙家军", "粥批", "农批", "op", "xxn",
    "拳师", "女拳", "龟男", "舔狗", "普信男", "国男", "捞女", "打拳", "饭圈化",
}

ALL_POLARIZATION_TERMS = (
    SLANG_GEOPOLITICS | SLANG_BRANDS | SLANG_PUBLIC_HEALTH | SLANG_FANDOM_GENDER
)

# 3. 否定词表（明确保留，绝不作为停用词删除）
NEGATION_WORDS = {
    "不", "没", "没有", "非", "无", "别", "未", "莫", "勿",
    "并非", "毫无", "从未", "从不", "决不", "绝不", "难以", "无法",
    "不能", "不会", "不是", "不懂", "不清", "不明", "不愿", "不肯",
    "不敢", "不配", "不屑", "不知", "不管", "不顾", "不论", "无论",
    "不了", "不到", "不住", "不起", "不及", "不足", "缺乏", "缺少",
}

# 4. 停用词表（已移除所有否定词）
STOPWORDS = {
    "的", "了", "在", "是", "我", "有", "和", "就", "人", "都", "一", "一个",
    "上", "也", "很", "到", "说", "要", "去", "你", "会", "着", "看", "好",
    "自己", "这", "那", "他", "她", "它", "他们", "我们", "你们", "别人", "他人",
    "什么", "怎么", "为什么", "因为", "所以", "但是", "然而", "如果", "虽然", "只是",
    "就是", "还是", "或者", "以及", "而且", "甚至", "其实", "可能", "应该", "需要",
    "觉得", "认为", "以为", "知道", "看到", "发现", "表现", "特征", "明显", "特别",
    "认知", "水平", "低", "高", "越", "这种", "那样", "这样", "东西", "事情", "问题",
    "时候", "地方", "方面", "一种", "很多", "所有", "任何", "总是", "往往", "基本",
    "完全", "非常", "比较", "有点", "一些", "一点", "真正", "已经", "正在", "可以",
    "能够", "而是", "不仅", "比如", "例如", "那么", "对于", "关于", "通过", "进行",
    "存在", "产生", "导致", "成为", "具有", "这个", "那个", "这些", "那些", "然后",
    "一样", "一般", "一直", "一定", "大家", "对方", "人家", "咱们", "出来",
    "起来", "下去", "过来", "过去", "开始", "之后", "之前", "以后", "以前", "之间",
} - NEGATION_WORDS

BIGRAM_EXCLUDE_PARTICLES = {
    "的", "地", "得", "了", "着", "过", "吗", "呢", "吧", "啊", "呀",
    "这", "那", "我", "你", "他", "她", "它", "也", "都", "就", "还", "又", "很", "更", "最",
}

# 5. 人工认知特征标注体系（19 大多标签维度）
COGNITIVE_TAXONOMY = {
    "元反讽/解构提问": {
        "keywords": {
            "提问者", "题主", "答主", "高赞", "评论区", "回答区",
            "好问题", "坏问题", "照照镜子", "现身说法", "对号入座",

        },
        "patterns": [
            # 1. 靶向嘲讽这个问题下的回答/评论区
            r"(?:这个问题|此问题|该问题|这话题|评论区|回答区|高赞|下面).{0,10}(?:很多|不少|一堆|好多|有些|某些|大部分|清一色)?(?:回答|答案|人|评论).{0,12}(?:低认知|认知低|典型表现|现身说法|对号入座|好笑|可笑|讽刺|爹味|优越感|自以为是)",

            # 2. 对“提/看/答这个问题”本身进行反讽解构（必须带评价性后缀，防“看到这个问题我想起…”误杀）
            r"(?:提|问|回答|点开|关注|刷|看|收藏).{0,6}(?:这个问题|这个话题|这类问题|这种问题).{0,12}(?:本身|就是|恰恰|正好|才|不就是|低认知|无聊|可笑|讽刺|优越感|焦虑|闲得)",

            # 3. 双向反讽：指责“热衷鉴别别人认知”的行为本身就是低认知
            r"认知.{0,4}低的人.{0,8}(?:喜欢|爱|热衷|都在|总想).{0,6}(?:回答|看|找|总结|鉴别|评价|指点|教导)",
            r"(?:喜欢|爱|热衷|天天|动不动).{0,6}(?:总结|鉴别|评价|定义|划分|分辨|分析).{0,8}(?:别人|他人|谁)?认知.{0,6}(?:本身|恰恰|才|就是|最|低认知)",

            # 4. 解构“贴标签/居高临下/爹味说教”的姿态
            r"(?:定义|评判|评价|鉴别|俯视|批判|指点|给别人).{0,6}(?:别人|他人|众生|低认知|贴标签|扣帽子|分三六九等).{0,8}(?:认知|优越感|好为人师|居高临下|爹味|自以为是)?",

            # 5. 知乎经典元反讽黑话与平台自嘲
            r"(?:大型|大型的)?(?:现身说法|对号入座|鉴低|自我介绍|照镜子|人类观察|奇观).{0,4}(?:现场|行为|大赏)?",
            r"(?:讽刺|可笑|好笑|幽默|滑稽)的是.{0,12}(?:回答|评论|问题|高赞|认知)",
            r"(?:知乎|B乎|逼乎).{0,8}(?:高赞|精英|用户|风气|经典|日常|现身说法|优越感)",
        ],
    },
    "亲密关系/家庭投射": {
        "keywords": {
            "老公", "老婆", "伴侣", "婚姻", "结婚", "婆婆", "公公", "岳母",
            "离婚", "出轨", "家务", "带娃", "婆媳", "另一半", "对象", "前任",
            "夫妻", "家庭", "父母", "公婆", "娘家", "婆家", "育儿", "家长",
        },
        "patterns": [
            r"(?:嫁给|娶了|找了).{0,6}(?:认知|低认知)",
            r"(?:老公|老婆|婆婆|对象|另一半).{0,8}(?:认知|沟通|讲理|吵架)",
        ],
    },
    "文化资本/世俗成就映射": {
        "keywords": {
            "学历", "文凭", "高考", "成绩", "名校", "985", "211", "大专", "知识储备",
            "本科", "研究生", "博士", "读书", "挣钱", "赚钱", "存款", "收入",
            "阶层", "阶级", "穷人", "富人", "底层", "精英", "文化水平", "文化程度",
        },
        "patterns": [
            # 1. 正向归因（整句级否定排除：过滤掉“不等于学历低、读书少”这类免责铺垫，同时防顿号并列漏网）
            r"(?:^|[，。；！？\n])\s*(?![^，。；！？\n]*(?:不等于|不等同|无关|不是|并非|不代表|没关系|毫无关系))[^，。；！？\n]{0,12}(?:学历低|低学历|没文化|读书少|不读书|文化水平低|知识储备不足|知识面窄)",

            # 2. 财富/阶层硬映射（将认知直接与搞钱、社会地位、贫富挂钩）
            r"(?:赚不到钱|挣不到钱|存不下钱|穷人思维|底层思维|社会底层|阶层固化|阶级固化|认知变现|配不上.{0,4}财富|认知决定.{0,4}(?:收入|财富|阶层|上限))",
            r"(?:普遍|一般|大多|通常).{0,6}穷|(?:就是|因为)穷|长期.{0,4}穷|金钱.{0,6}(?:犒劳|奖励|附带效应|衡量|证明)",

            # 3. 反向解构唯学历论（明确把高学历/名校作为反讽或对比的核心靶子）
            r"(?:高学历|名校|985|211|硕士|博士|研究生|精英|有钱人|富人).{0,10}(?:认知低|认知水平低|巨婴|没常识|一样蠢|也犯蠢|思维固化)",

            # 4. 分点小标题命中（确保文化资本是独立论点，而非首段客套话）
            r"(?:^|\n)\s*(?:\d+|[一二三四五六七八九十])[、.．]\s*[^\n]{0,15}(?:学历|文凭|读书|知识储备|赚钱|收入|阶层|阶级|穷人|富人)",
        ],
    },
    "非黑即白/二极管思维": {
        "keywords": {
            "非黑即白", "二极管", "二元对立", "极端", "绝对化", "好人坏人", "二元思维",
            "不是就是", "要么", "非此即彼", "一刀切", "全盘否定", "全盘接受",
            "双标", "站队", "标签化", "刻板印象", "对立", "非友即敌", "贴标签",
            "对立面",
        },
        "patterns": [
            r"不是.{1,6}就是",
            r"只有.{1,4}和.{1,4}两种",
            r"非.{1,4}即.{1,4}",
            r"(?:绝对|视为).{0,4}对立面",
        ],
    },
    "缺乏逻辑/事实观点不分": {
        "keywords": {
            # 剔除“逻辑/事实/观点/立场/理性/归因”等高频元话语词，仅保留高纯度失能/谬误词
            "逻辑混乱", "没有逻辑", "不讲逻辑", "缺乏逻辑", "逻辑硬伤", "逻辑闭环",
            "偷换概念", "滑坡谬误", "以偏概全", "幸存者偏差", "因果倒置", "强行因果",
            "循环论证", "双重标准", "双标", "自相矛盾", "前后矛盾", "无法自洽",
            "抛开事实", "胡搅蛮缠", "诡辩", "东拉西扯", "上句不搭下句", "前言不搭后语",
            "诉诸人身", "诉诸权威", "就事论事", "扣帽子", "贴标签", "赢学", "赢学家",
        },
        "patterns": [
            # 1. 事实 / 观点 / 立场 / 情绪 混淆（精准锁定“混淆/替代”，避开“事实上/我的观点是”）
            r"(?:分不清|混淆|分不明白|搞混).{0,6}(?:事实|观点|立场|情绪|感受|客观|主观)",
            r"(?:把|将).{0,6}(?:观点|立场|情绪|感受|个案|身边).{0,6}(?:当成|当作|等同于|视为).{0,6}(?:事实|真理|规律|全部|普遍)",
            r"(?:只看|只讲|只有|立场先行).{0,6}(?:立场|站队|情绪|输赢).{0,8}(?:不看|不讲|不管|无视).{0,6}(?:事实|是非|对错|逻辑|道理)",
            r"(?:抛开|无视|不顾|脱离).{0,4}(?:事实|前提|上下文|语境|数据).{0,6}(?:不谈|说话|下结论|输出|批判)",

            # 2. 逻辑失能与结构性谬误（补全常见谬误及“相关性/个案当因果”）
            r"(?:没有|不讲|缺乏|毫无|不懂|违背).{0,4}(?:基本)?逻辑",
            r"逻辑.{0,4}(?:混乱|不通|硬伤|断裂|跳跃|死循环|闭环|自洽不了)",
            r"(?:偷换概念|因果倒置|以偏概全|幸存者偏差|滑坡谬误|循环论证|双重标准)",
            r"(?:把|将).{0,6}(?:相关性|先后|巧合|个案|特例).{0,6}(?:当成|当作|等同于|归因于).{0,6}(?:因果|必然|普遍|规律)",

            # 3. 论证跑偏、不可证伪赢学与无效辩论
            r"(?:自相矛盾|前后矛盾|自己打自己脸|无法自洽|无法立论|自洽封闭|没有辨别是非)",
            r"(?:不|不会|无法|很难).{0,4}就事论事",
            r"(?:胡搅蛮缠|强词夺理|诡辩|东拉西扯|顾左右而言他|偷换论点|转移话题)",
            r"(?:辩不过|说不过|理屈词穷).{0,8}(?:人身攻击|扣帽子|贴标签|翻旧账|骂人|拉黑)",
            r"怎么.{0,4}都(?:是|算)赢|赢麻了",
        ],
    },
    "情绪化/易怒失控": {
        "keywords": {
            # 剔除“情绪/包容性/焦虑/情绪稳定/失控”等泛化词，仅保留高纯度易怒、暴躁与情绪失控词
            "情绪化", "易怒", "暴躁", "暴怒", "冲动", "发脾气", "坏脾气", "脾气差",
            "一点就着", "一点就炸", "破防", "玻璃心", "恼羞成怒", "情绪失控",
            "宣泄", "发泄", "怨气", "戾气", "歇斯底里", "狂躁", "迁怒",
            "情绪上头", "情绪垃圾桶", "路怒", "无能狂怒", "巨婴",
        },
        "patterns": [
            # 1. 情绪/情感主导认知/压倒理性
            r"(?:用|以|凭|靠)(?:情绪|情感).{0,6}(?:思考|判断|决策|解决问题|做事|看世界)",
            r"情绪.{0,4}(?:代替|压倒|支配|左右|控制|绑架|凌驾).{0,6}(?:逻辑|理性|理智|思考|大脑|事实)",
            r"情绪的(?:奴隶|俘虏)",
            r"(?:情绪|脾气|心态).{0,4}失控",

            # 2. 阈值极低、一点小事就爆发
            r"(?:一点|一点点|稍微|动不动|稍微不顺心|鸡毛蒜皮).{0,8}(?:就|便).{0,4}(?:炸|急|怒|发火|发脾气|暴跳如雷|破防|崩溃|骂人|翻脸)",
            r"(?:控制不住|管不住|管理不好|不会控制).{0,6}(?:情绪|脾气|怒火)",

            # 3. 情绪外溢与防御性暴怒
            r"(?:把|将).{0,4}(?:别人|家人|伴侣|身边人|弱者).{0,6}(?:当成|当作).{0,4}(?:情绪垃圾桶|出气筒)",
            r"(?:听不得|受不了|接受不了).{0,6}(?:批评|反对|不同意见|实话).{0,8}(?:就|便).{0,6}(?:炸|急眼|发火|暴怒|破防|人身攻击)",
        ],
    },
    "习惯性反驳/爱抬杠": {
        "keywords": {
            "反驳", "习惯性反驳", "反驳型人格", "抬杠", "杠精", "唱反调",
            "挑刺", "钻牛角尖", "嘴硬", "胜负欲", "为了反对而反对",
            "吹毛求疵", "强辩", "诡辩", "死鸭子嘴硬",
        },
        "patterns": [
            r"习惯性反驳|反驳型人格",
            r"(?:张口|开口|上来|总是|永远).{0,3}(?:否定|反驳|抬杠)",
            r"为.{0,3}(?:反对|反驳)而(?:反对|反驳)",
            r"(?:只会|一味|全盘)否定",
            r"(?:没|不)听完.{0,4}(?:反驳|否定|插嘴|打断)",
            r"(?:只|光)顾着.{0,3}(?:赢|辩赢|反驳)",
        ],
    },
    "盲目自信/好为人师": {
        "keywords": {
            "盲目自信", "自以为是", "好为人师", "达克效应", "优越感", "傲慢", "夸夸其谈",
            "自大", "指点江山", "说教", "爹味", "自我感觉良好", "无知者无畏",
            "井底之蛙", "坐井观天", "装懂", "懂王", "谦虚", "信口开河", "牛哄哄",
            "一知半解", "半瓶子", "自视甚高", "狂妄", "普信", "自诩", "元认知",
        },
        "patterns": [
            r"好为人师",
            r"盲目自信",
            r"自我感觉良好",
            r"什么都懂",
            r"(?:不知道|意识不到|认知不到)自己.{0,4}(?:不懂|不知道|无知)",
            r"(?:觉得|认为)自己.{0,8}(?:很懂|认知.{0,2}高|很聪明|全懂|了不起)",
            r"(?:常识匮乏|无比自信|知道自己蠢.{0,6}为傲)",
        ],
    },
    "人身攻击/扣帽子": {
        "keywords": {
            "人身攻击", "扣帽子", "谩骂", "侮辱", "骂人", "道德绑架", "网暴",
            "喷子", "键盘侠", "恶意", "诋毁", "造谣", "贴标签", "站道德制高点",
            "侮辱性", "粗口", "脏话", "攻击性",
        },
        "patterns": [
            r"人身攻击",
            r"扣.{0,8}帽子",
            r"道德绑架",
            r"站在道德",
        ],
    },
    "理解障碍/听不懂人话": {
        "keywords": {
            "听不懂", "听不懂人话", "理解能力", "理解不了", "抓不住重点",
            "鸡同鸭讲", "夏虫不可语冰", "牛头不对马嘴", "断章取义", "曲解", "执拗",
            "阅读理解", "车轱辘话", "沟通成本", "不在一个频道", "共情能力", "不听劝",
        },
        "patterns": [
            r"听不懂",
            r"理解不了",
            r"抓不住重点",
            r"不在一个.{0,3}(?:频道|维度|层次)",
        ],
    },
    "固步自封/拒绝新事物": {
        "keywords": {
            "固步自封", "固执", "守旧", "排斥", "拒绝改变", "思维定式", "思维固化", "拒绝沟通",
            "信息茧房", "路径依赖", "墨守成规", "老一套", "顽固", "封闭",
            "不愿学习", "停止学习", "舒适区", "抗拒", "观念陈旧", "不能接受自己错",
            "认死理", "固有认知", "刻板印象", "执迷不悟", "油盐不进", "死不认错", "错了不认",
        },
        "patterns": [
            r"拒绝.{0,4}(?:改变|新事物|接受|学习|承认)",
            r"固步自封",
            r"不愿.{0,3}改变",
            r"死犟|不听劝|不撞南墙",
            r"(?:从不|不会|不).{0,2}(?:认错|承认错误)|错了不认",
        ],
    },
    "低信息搜集/轻信盲从": {
        "keywords": {
            "信息茧房", "信息差", "盲从", "跟风", "轻信", "迷信", "阴谋论",
            "谣言", "独立思考", "乌合之众", "人云亦云", "洗脑", "收割",
            "韭菜", "智商税", "玄学", "偏听偏信", "碎片化", "奶头乐", "世界互联网",
            "道听途说", "交叉验证", "伪科学", "开光", "星座", "算命", "风水",
            "偏方", "古法", "传武", "伪史论", "永乐大典", "保健品", "传销", "神药",
        },
        "patterns": [
            r"独立思考",
            r"人云亦云",
            r"(?:收集|搜集).{0,4}信息",
            r"信息.{0,3}(?:闭塞|匮乏|单一)",
            r"(?:不|懒得|从不|不会).{0,3}(?:求证|核实|查证)",
            r"(?:信|迷信|吹捧|推崇).{0,3}中医",
            r"直播间.{0,8}(?:九块九|保健品|神药|下单|被骗)",
            r"什么都(?:相信|信).{0,8}什么都不信",
        ],
    },
    "归因偏差/推卸责任": {
        "keywords": {
            "推卸责任", "甩锅", "抱怨", "怨天尤人", "受害者", "归因", "内耗",
            "自省", "反思", "逃避", "借口", "都是别人的错", "原生家庭",
            "宿命论", "嫉妒", "仇富", "见不得别人好", "偏见",
        },
        "patterns": [r"推卸责任", r"怨天尤人", r"都是.{0,4}的错", r"从不.{0,3}反思"],
    },
    "立场站队/部落主义": {
        "keywords": {
            "站队", "粉黑", "饭圈", "非友即敌", "非此即彼", "非黑即白",
            "二极管", "党同伐异", "排除异己", "抱团", "扣帽子", "打成",
            "宏大叙事", "精神股东", "护主", "脑残粉", "黑粉", "引战", "对立",
            "境外势力", "歌功颂德",
        },
        "patterns": [
            # 1. 品牌/作品/阵营粉黑对立
            r"(?:支持|反对|吹|捧|黑|骂|喷|站队).{0,4}(?:华为|小米|苹果|菊花|猴米|海军|米粉|果粉|原神|米哈游|索尼|任天堂)",

            # 2. 国际/社会争议话题的站队
            r"(?:支持|反对|挺|反|吹|黑|站队).{0,4}(?:俄罗斯|乌克兰|以色列|巴勒斯坦|美国|日本|欧美|西方|俄乌|巴以|中美|中日|中医|西医|转基因|男权|女权)",

            # 3. 争议话题 + 立场/撕裂共现
            r"(?:俄乌|巴以|疫情|中医|西医|华为|小米|苹果|原神|转基因|男女对立|地域黑).{0,8}(?:立场|站队|争论|撕逼|对立|吵架|互喷|划分阵营)",

            # 4. 群体标签化与“非友即敌”句式
            r"(?:不认同|反对|质疑|批评).{0,8}(?:就是|就等于|便成了|被打成).{0,6}(?:汉奸|美分|五毛|粉红|公知|水军|黑子|敌对|异类|境外势力)",
            r"(?:只问|只看|只有)立场.{0,6}(?:不问|不看|不管)(?:是非|事实|对错|黑白)",
            r"(?:分不清|分不清楚).{0,4}(?:国家|政党|政府)",

            # 5. 沉迷宏大叙事
            r"(?:整天|天天|动不动|满嘴|沉迷|关心).{0,6}(?:国家大事|国际局势|世界格局|大棋|下大棋|宏大叙事)",
        ],
    },
    "威权崇拜/精神股东": {
        "keywords": {
            "强权", "权威", "暴君", "独裁", "独裁者", "弱肉强食", "尊卑", "等级",
            "统治者", "股东", "咱妈", "举国体制", "宏观叙事", "哲人王", "恩赐",
            "家畜", "牛马", "奴性", "青天大老爷", "明君",
        },
        "patterns": [
            r"国家出手|管管",
            r"统治者视角|上帝视角",
            r"(?:代入|带入).{0,4}(?:统治者|皇帝|老板|资本家|股东)",
            r"不爱具体的人",
            r"崇拜.{0,3}(?:强权|权威|暴君|独裁)",
        ],
    },
    "风险盲区/线性决定论": {
        "keywords": {
            "风险", "代价", "副作用", "杠杆", "周期", "回撤", "概率论", "因果论",
            "权衡", "费效比", "取舍", "幸存者偏差", "确定性", "不确定性", "盈亏比", "黑天鹅",
        },
        "patterns": [
            r"既要.{0,8}又要",
            r"因果论.{0,6}概率论|概率论.{0,6}因果论",
            r"(?:只|光)看.{0,4}(?:收益|好处|眼前)",
            r"(?:无视|忽视|不懂|不考虑).{0,4}(?:风险|代价|周期|概率|约束|成本)",
        ],
    },
    "单一归因/类比依赖": {
        "keywords": {
            "万事大吉", "第一性原理", "刻舟求剑", "守株待兔", "着相", "照书念经",
            "生搬硬套", "死记硬背", "表面现象", "头痛医头", "脚痛医脚", "因果倒置",
        },
        "patterns": [
            r"哎.{0,3}资本",
            r"解释一切|万能钥匙",
            r"类比思维|只会类比|过度类比",
            r"(?:只|光)看表面|透过现象",
            r"要鱼不要渔|授人以鱼",
            r"(?:只|光)关心.{0,4}(?:答案|步骤|结论)",
        ],
    },
    "规则边界盲区/协作摩擦": {
        "keywords": {
            "边界感", "没边界", "分寸感", "公共场合", "插队", "外放",
            "人车分流", "人车分离", "契约精神", "规则意识", "换位思考",
        },
        "patterns": [
            r"打断.{0,4}(?:说话|讲话|发言)",
            r"(?:没|不)听完.{0,4}(?:就|开始|直接)",
            r"电梯.{0,4}按钮",
            r"不懂.{0,4}(?:规则|流程|常识|边界)",
            r"(?:缺乏|没有).{0,3}(?:边界感|常识|换位思考|分寸)",
        ],
    },
    "外显符号/浅层贴标": {
        "keywords": {
            "感叹号", "配享太庙", "口头禅", "标语", "拖鞋", "染发",
            "浓妆", "纹身", "精神小伙", "社会摇", "鬼火",
        },
        "patterns": [
            r"挂在?嘴边",
            r"张口闭口",
            r"通篇.{0,3}感叹号|满屏.{0,3}感叹号",
            r"说话.{0,4}(?:语气|节奏|口癖)",
            r"(?:看|通过).{0,4}(?:穿衣|穿着|手机|头像|网名|车标)",
        ],
    },
}

# 将自定义词典、立场黑话词库以及 19 维认知词库全量同步至 jieba，避免长词被切碎导致漏召回
ALL_TAXONOMY_KEYWORDS = {
    kw for cfg in COGNITIVE_TAXONOMY.values() for kw in cfg["keywords"]
}
for w in set(CUSTOM_WORDS) | ALL_POLARIZATION_TERMS | ALL_TAXONOMY_KEYWORDS:
    if len(w) >= 2:
        jieba.add_word(w)

# 6. 立场站队细分议题靶点（已纳入谐音黑话）
POLARIZATION_SUBTOPICS = {
    "地缘与国际冲突 (含黄鹅/乌贼/殖人等)": SLANG_GEOPOLITICS,
    "商业品牌与消费阵营 (含菊花/猴米/迪子等)": SLANG_BRANDS,
    "公共卫生与科学争议 (含共存/清零/中医等)": SLANG_PUBLIC_HEALTH,
    "文化娱乐与饭圈性别 (含原批/拳师/龟男等)": SLANG_FANDOM_GENDER,
}

COMPILED_TAXONOMY = {
    dim: {
        "keywords": cfg["keywords"],
        "patterns": [re.compile(p) for p in cfg["patterns"]],
    }
    for dim, cfg in COGNITIVE_TAXONOMY.items()
}

SENTENCE_SPLIT_PATTERN = re.compile(r"[。！？；\n\r]+")
CLAUSE_SPLIT_PATTERN = re.compile(r"[，。！？；：、\n\r\t…—\(\)（）【】「」『』“”\"'《》<>]+")
NORM_CHAR_PATTERN = re.compile(r"[^\u4e00-\u9fa5a-zA-Z0-9]")
CN_PURE_PATTERN = re.compile(r"^[\u4e00-\u9fa5]+$")

TRAILER_STRIP_PATTERNS = [
    re.compile(r"图片文案均来源于网络.*", re.DOTALL),
    re.compile(r"本文图文源于网络.*", re.DOTALL),
    re.compile(r"感谢你在这么多回答中.*", re.DOTALL),
    re.compile(r"感谢阅读，欢迎关注.*", re.DOTALL),
    re.compile(r"我是\s*@.*", re.DOTALL),
    re.compile(r"欢迎关注我.*", re.DOTALL),
]

AI_LIST_PATTERN = re.compile(
    r"(?:^|\n)\s*(?:[1-9一二三四五六七八九十]+[\.、．\)）]|第[一二三四五六七八九十]+)"
)
AI_OUTRO_PATTERN = re.compile(
    r"(?:综上所述|总而言之|希望以上|点个赞|关注我|欢迎在评论区|共勉|以此共勉)"
)
ABSOLUTE_WORDS_PATTERN = re.compile(
    r"(?:凡是|一定|永远|绝对|必然|百分百|100%|99%|所有人都|全部都|毫无例外|根本不|从来不)"
)
DISCLAIMER_PATTERN = re.compile(
    r"(?:学历|文凭|金钱|财富|收入|挣钱|赚钱|读书).{0,8}(?:不等于|不等同|无关|没有必然|不能代表|不代表)"
)


def strip_promo_trailer(text: str) -> str:
    cleaned = text
    for pat in TRAILER_STRIP_PATTERNS:
        cleaned = pat.sub("", cleaned)
    return cleaned.strip()


def normalize_for_dedup(text: str) -> str:
    core = strip_promo_trailer(text)
    return NORM_CHAR_PATTERN.sub("", core).lower()


def get_shingles(norm_text: str, k: int = 5) -> set[str]:
    if len(norm_text) < k:
        return {norm_text}
    return {norm_text[i : i + k] for i in range(len(norm_text) - k + 1)}


def deduplicate_records(records: list[dict]) -> tuple[list[dict], dict]:
    sorted_recs = sorted(
        records,
        key=lambda r: (-int(r.get("voteup_count") or 0), int(r.get("created_time") or 0)),
    )

    seen_hashes: dict[str, dict] = {}
    canonical_shingles: list[tuple[int, set[str], dict]] = []
    unique_records: list[dict] = []
    dup_clusters: dict[str, list[dict]] = {}

    exact_dup_count = 0
    near_dup_count = 0
    matrix_remix_count = 0

    for rec in sorted_recs:
        raw_text = rec.get("content_text", "")
        norm = normalize_for_dedup(raw_text)
        n_len = len(norm)

        if n_len >= 10:
            text_hash = hashlib.md5(norm.encode("utf-8")).hexdigest()
            if text_hash in seen_hashes:
                master = seen_hashes[text_hash]
                dup_clusters.setdefault(master["id"], [master]).append(rec)
                exact_dup_count += 1
                continue
        else:
            text_hash = None

        matched_master = None
        match_type = None
        if n_len >= 40:
            shingles = get_shingles(norm, k=5)
            for cand_len, cand_shingles, cand_rec in canonical_shingles:
                if cand_len < n_len * 0.40 or cand_len > n_len * 2.50:
                    continue
                inter = len(shingles & cand_shingles)
                if inter == 0:
                    continue
                union = len(shingles | cand_shingles)
                sim = inter / union
                if sim >= 0.80:
                    matched_master = cand_rec
                    match_type = "near"
                    break
                elif sim >= 0.45:
                    matched_master = cand_rec
                    match_type = "matrix"
                    break

            if matched_master is not None:
                dup_clusters.setdefault(matched_master["id"], [matched_master]).append(rec)
                if match_type == "near":
                    near_dup_count += 1
                else:
                    matrix_remix_count += 1
                continue

            canonical_shingles.append((n_len, shingles, rec))

        if text_hash:
            seen_hashes[text_hash] = rec

        rec["duplicate_count"] = 1
        unique_records.append(rec)

    for rec in unique_records:
        if rec["id"] in dup_clusters:
            rec["duplicate_count"] = len(dup_clusters[rec["id"]])

    stats = {
        "raw_id_unique": len(records),
        "exact_dup_removed": exact_dup_count,
        "near_dup_removed": near_dup_count,
        "matrix_remix_removed": matrix_remix_count,
        "final_unique": len(unique_records),
        "dup_clusters": dup_clusters,
    }
    return unique_records, stats


def classify_bucket(text: str, length_no_ws: int) -> str:
    if length_no_ws < 15:
        return "short_noise"

    list_hits = len(AI_LIST_PATTERN.findall(text))
    outro_hits = len(AI_OUTRO_PATTERN.findall(text))
    if list_hits >= 3 and outro_hits >= 1:
        return "suspected_ai_slop"

    return "valid_human"


def analyze_text_views(text: str) -> dict:
    core_text = strip_promo_trailer(text)
    clauses = CLAUSE_SPLIT_PATTERN.split(core_text)

    substantive_tokens = []
    neg_augmented_tokens = []
    negation_hits = []
    raw_adjacent_bigrams = []

    for clause in clauses:
        clause = clause.strip()
        if not clause:
            continue

        raw_words = [w.strip() for w in jieba.lcut(clause) if w.strip()]

        for i in range(len(raw_words) - 1):
            w1, w2 = raw_words[i], raw_words[i + 1]
            if not (CN_PURE_PATTERN.match(w1) and CN_PURE_PATTERN.match(w2)):
                continue
            if w1 in BIGRAM_EXCLUDE_PARTICLES or w2 in BIGRAM_EXCLUDE_PARTICLES:
                continue
            w1_valid = (w1 in NEGATION_WORDS) or (w1 not in STOPWORDS and len(w1) >= 2)
            w2_valid = (w2 in NEGATION_WORDS) or (w2 not in STOPWORDS and len(w2) >= 2)
            if w1_valid and w2_valid:
                raw_adjacent_bigrams.append(f"{w1}+{w2}")

        for w in raw_words:
            # 统一转小写以匹配如 op / xxn 等字母黑话，同时保留纯中文词
            w_lower = w.lower()
            is_valid_slang = w_lower in ALL_POLARIZATION_TERMS
            if not (CN_PURE_PATTERN.match(w) or is_valid_slang):
                continue

            if w in NEGATION_WORDS:
                negation_hits.append(w)
                neg_augmented_tokens.append(w)
                if len(w) >= 2:
                    substantive_tokens.append(w)
            elif is_valid_slang or (w not in STOPWORDS and len(w) >= 2):
                token_val = w_lower if is_valid_slang else w
                substantive_tokens.append(token_val)
                neg_augmented_tokens.append(token_val)

    return {
        "substantive_tokens": substantive_tokens,
        "neg_augmented_tokens": neg_augmented_tokens,
        "negation_hits": negation_hits,
        "bigrams": raw_adjacent_bigrams,
    }


def annotate_cognitive_traits(text: str, tokens_set: set[str]) -> list[str]:
    core_text = strip_promo_trailer(text)
    core_lower = core_text.lower()
    matched_dims = []
    for dim, cfg in COMPILED_TAXONOMY.items():
        if tokens_set & cfg["keywords"]:
            matched_dims.append(dim)
            continue
        for pat in cfg["patterns"]:
            if pat.search(core_lower):
                matched_dims.append(dim)
                break
    return matched_dims


def extract_best_snippet(text: str, dim: str, max_len: int = 120) -> str:
    core_text = strip_promo_trailer(text)
    cfg = COMPILED_TAXONOMY[dim]
    sentences = SENTENCE_SPLIT_PATTERN.split(core_text)
    for sent in sentences:
        sent = sent.strip()
        if len(sent) < 10 or len(sent) > max_len:
            continue
        sent_lower = sent.lower()
        if any(kw in sent_lower for kw in cfg["keywords"]) or any(
            p.search(sent_lower) for p in cfg["patterns"]
        ):
            return sent
    clean_flat = re.sub(r"\s+", " ", core_text)
    return clean_flat[:max_len] + ("..." if len(clean_flat) > max_len else "")


class TermStatsTracker:
    def __init__(self):
        self.tf = Counter()
        self.df = Counter()
        self.authors: dict[str, set[str]] = defaultdict(set)

    def update(self, items: list[str], author_id: str):
        if not items:
            return
        self.tf.update(items)
        unique_items = set(items)
        self.df.update(unique_items)
        for item in unique_items:
            self.authors[item].add(author_id)

    def get_summary(self, item: str) -> dict:
        tf_val = self.tf[item]
        df_val = self.df[item]
        af_val = len(self.authors[item])
        return {
            "term": item,
            "tf": tf_val,
            "df": df_val,
            "af": af_val,
            "tf_per_doc": round(tf_val / df_val, 2) if df_val else 0.0,
        }

    def top_n(self, n: int = 30, sort_by: str = "af") -> list[dict]:
        all_items = list(self.tf.keys())
        if sort_by == "af":
            all_items.sort(key=lambda w: (len(self.authors[w]), self.df[w], self.tf[w]), reverse=True)
        elif sort_by == "df":
            all_items.sort(key=lambda w: (self.df[w], len(self.authors[w]), self.tf[w]), reverse=True)
        else:
            all_items.sort(key=lambda w: (self.tf[w], self.df[w]), reverse=True)
        return [self.get_summary(w) for w in all_items[:n]]


def compute_monroe_log_odds(
    target_counts: Counter,
    ref_counts: Counter,
    bg_counts: Counter,
    target_af: dict[str, set[str]],
    min_af: int = 3,
    prior_strength: float = 500.0,
) -> list[dict]:
    vocab = set(target_counts.keys()) | set(ref_counts.keys())
    n_target = sum(target_counts.values())
    n_ref = sum(ref_counts.values())
    n_bg = sum(bg_counts.values())

    if n_target == 0 or n_ref == 0 or n_bg == 0:
        return []

    results = []
    for w in vocab:
        c_t = target_counts[w]
        c_r = ref_counts[w]
        af_t = len(target_af.get(w, set()))

        if af_t < min_af or c_t < 3:
            continue

        alpha_w = max(0.01, prior_strength * (bg_counts[w] / n_bg))
        alpha_0 = prior_strength

        num_t = c_t + alpha_w
        den_t = n_target + alpha_0 - num_t
        num_r = c_r + alpha_w
        den_r = n_ref + alpha_0 - num_r

        if den_t <= 0 or den_r <= 0:
            continue

        log_odds_t = math.log(num_t / den_t)
        log_odds_r = math.log(num_r / den_r)
        delta = log_odds_t - log_odds_r

        variance = (1.0 / num_t) + (1.0 / num_r)
        z_score = delta / math.sqrt(variance)

        if z_score > 0:
            results.append(
                {
                    "term": w,
                    "z_score": round(z_score, 2),
                    "log_odds": round(delta, 2),
                    "target_capped_tf": c_t,
                    "ref_capped_tf": c_r,
                    "target_af": af_t,
                }
            )

    results.sort(key=lambda x: x["z_score"], reverse=True)
    return results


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


def spearman_corr(x: list[float], y: list[float]) -> float:
    if len(x) < 3 or len(x) != len(y):
        return 0.0
    rx = rank_data(x)
    ry = rank_data(y)
    mx, my = statistics.mean(rx), statistics.mean(ry)
    num = sum((a - mx) * (b - my) for a, b in zip(rx, ry))
    den_x = sum((a - mx) ** 2 for a in rx)
    den_y = sum((b - my) ** 2 for b in ry)
    if den_x == 0 or den_y == 0:
        return 0.0
    return num / math.sqrt(den_x * den_y)


def get_author_uid(rec: dict) -> str:
    author = rec.get("author") or {}
    aid = author.get("id") or ""
    aname = author.get("name") or ""
    if aid and aid != "0":
        return f"id:{aid}"
    if aname and aname not in ("匿名用户", "知乎用户", "未知"):
        return f"name:{aname}"
    return f"anon:{rec['id']}"


def main():
    raw_records = []
    seen_ids = set()
    with open(INPUT_FILE, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            rec = json.loads(line)
            if rec["id"] in seen_ids:
                continue
            seen_ids.add(rec["id"])
            raw_records.append(rec)

    # 第一步：跨 ID 内容去重
    records, dedup_stats = deduplicate_records(raw_records)

    with open(AUDIT_DUP_FILE, "w", encoding="utf-8") as df:
        clusters = sorted(dedup_stats["dup_clusters"].values(), key=len, reverse=True)
        df.write(f"共检测到 {len(clusters)} 组跨 ID 重复/矩阵洗稿回答簇：\n\n")
        for idx, group in enumerate(clusters, 1):
            df.write(f"=== 重复簇 #{idx} (共 {len(group)} 个不同回答ID) ===\n")
            for item in group:
                author_name = (item.get("author") or {}).get("name", "未知")
                ts = item.get("created_time") or 0
                dt_str = datetime.fromtimestamp(ts).strftime("%Y-%m-%d %H:%M") if ts else ""
                df.write(
                    f"  - ID: {item['id']} | 答主: {author_name} | 时间: {dt_str} | 赞同: {item.get('voteup_count', 0)}\n"
                )
            df.write("【主样本内容】：\n" + group[0].get("content_text", "") + "\n\n")

    # 第二步：分桶清洗、多视图分词与多维度标注
    bucket_counter = Counter()
    valid_records = []
    slop_samples = []

    substantive_tracker = TermStatsTracker()
    neg_tracker = TermStatsTracker()
    bigram_tracker = TermStatsTracker()
    unclassified_term_tracker = TermStatsTracker()  # 专门追踪“双层真残差”回答的高频实词

    bg_all_counts = Counter()
    high_vote_counts = Counter()
    high_vote_af: dict[str, set[str]] = defaultdict(set)
    low_vote_counts = Counter()

    controversial_counts = Counter()
    controversial_af: dict[str, set[str]] = defaultdict(set)
    consensus_counts = Counter()

    taxonomy_stats = {dim: {"records": [], "authors": set()} for dim in COGNITIVE_TAXONOMY}
    subtopic_stats = {k: {"records": [], "authors": set()} for k in POLARIZATION_SUBTOPICS}

    with open(OUTPUT_CLEANED_FILE, "w", encoding="utf-8") as out_f:
        for rec in records:
            text = rec.get("content_text", "")
            c_len = rec.get("content_length_no_ws", 0)
            bucket = classify_bucket(text, c_len)
            bucket_counter[bucket] += 1

            c_time = rec.get("created_time") or 0
            u_time = rec.get("updated_time") or c_time
            votes = int(rec.get("voteup_count") or 0)
            comments = int(rec.get("comment_count") or 0)
            author_uid = get_author_uid(rec)

            is_edited = (u_time - c_time) > 3600
            controversy_ratio = round(comments / (votes + 1), 4)
            abs_hits = len(ABSOLUTE_WORDS_PATTERN.findall(text))

            if bucket == "valid_human":
                views = analyze_text_views(text)
                sub_tokens = views["substantive_tokens"]
                aug_tokens = views["neg_augmented_tokens"]
                neg_hits = views["negation_hits"]
                bigrams = views["bigrams"]
                aug_set = set(aug_tokens)
                cognitive_tags = annotate_cognitive_traits(text, aug_set)
                matched_subtopics = [
                    sub_name
                    for sub_name, sub_kws in POLARIZATION_SUBTOPICS.items()
                    if aug_set & sub_kws
                ]
            else:
                sub_tokens, aug_tokens, neg_hits, bigrams = [], [], [], []
                cognitive_tags, matched_subtopics = [], []

            enriched = {
                "id": rec["id"],
                "author_uid": author_uid,
                "author_name": (rec.get("author") or {}).get("name", ""),
                "post_date": datetime.fromtimestamp(c_time).strftime("%Y-%m-%d") if c_time else "",
                "voteup_count": votes,
                "comment_count": comments,
                "controversy_ratio": controversy_ratio,
                "content_length_no_ws": c_len,
                "is_edited": is_edited,
                "duplicate_count": rec.get("duplicate_count", 1),
                "absolute_word_hits": abs_hits,
                "negation_word_hits": len(neg_hits),
                "cognitive_tags": cognitive_tags,
                "polarization_subtopics": matched_subtopics,
                "bucket": bucket,
                "content_text": text,
                "substantive_tokens": sub_tokens,
                "bigrams": bigrams,
            }
            out_f.write(json.dumps(enriched, ensure_ascii=False) + "\n")

            if bucket == "suspected_ai_slop":
                slop_samples.append(enriched)
            elif bucket == "valid_human":
                valid_records.append(enriched)

                substantive_tracker.update(sub_tokens, author_uid)
                neg_tracker.update(neg_hits, author_uid)
                bigram_tracker.update(bigrams, author_uid)

                # 仅在双层均未命中时才计入真残差词频追踪，排除已被立场靶点解释的样本
                if not cognitive_tags and not matched_subtopics:
                    unclassified_term_tracker.update(sub_tokens, author_uid)

                capped_aug_counts = Counter(
                    {w: min(c, PER_DOC_TERM_CAP) for w, c in Counter(aug_tokens).items()}
                )
                bg_all_counts.update(capped_aug_counts)
                unique_aug = set(aug_tokens)

                if votes >= HIGH_VOTE_THRESHOLD:
                    high_vote_counts.update(capped_aug_counts)
                    for w in unique_aug:
                        high_vote_af[w].add(author_uid)
                else:
                    low_vote_counts.update(capped_aug_counts)

                if comments >= 5 and controversy_ratio >= 0.5:
                    controversial_counts.update(capped_aug_counts)
                    for w in unique_aug:
                        controversial_af[w].add(author_uid)
                elif votes >= 20 and controversy_ratio < 0.2:
                    consensus_counts.update(capped_aug_counts)

                for dim in cognitive_tags:
                    taxonomy_stats[dim]["records"].append(enriched)
                    taxonomy_stats[dim]["authors"].add(author_uid)

                for sub_name in matched_subtopics:
                    subtopic_stats[sub_name]["records"].append(enriched)
                    subtopic_stats[sub_name]["authors"].add(author_uid)

    with open(AUDIT_SLOP_FILE, "w", encoding="utf-8") as af:
        for idx, s in enumerate(slop_samples[:15], 1):
            af.write(
                f"=== 样本 #{idx} (赞同: {s['voteup_count']}, 字数: {s['content_length_no_ws']}) ===\n"
            )
            af.write(s["content_text"] + "\n\n")

    # ================= 计算高阶指标与导出报告 =================
    total_raw = dedup_stats["raw_id_unique"]
    total_unique = dedup_stats["final_unique"]
    n_valid = len(valid_records)
    unique_valid_authors = len({r["author_uid"] for r in valid_records})

    top_sub_by_af = substantive_tracker.top_n(30, sort_by="af")
    top_sub_by_tf = substantive_tracker.top_n(20, sort_by="tf")
    top_neg_words = neg_tracker.top_n(15, sort_by="df")
    top_bigrams_by_af = bigram_tracker.top_n(25, sort_by="af")

    hv_log_odds = compute_monroe_log_odds(
        high_vote_counts,
        low_vote_counts,
        bg_all_counts,
        high_vote_af,
        min_af=MIN_AUTHOR_FREQ,
        prior_strength=PRIOR_STRENGTH,
    )[:15]

    ct_log_odds = compute_monroe_log_odds(
        controversial_counts,
        consensus_counts,
        bg_all_counts,
        controversial_af,
        min_af=MIN_AUTHOR_FREQ,
        prior_strength=PRIOR_STRENGTH,
    )[:15]

    # 汇总 19 大认知特征维度
    taxonomy_summary = []
    for dim, info in taxonomy_stats.items():
        recs = info["records"]
        cnt = len(recs)
        af_cnt = len(info["authors"])
        avg_votes = round(statistics.mean([r["voteup_count"] for r in recs]), 1) if recs else 0.0
        avg_controv = round(statistics.mean([r["controversy_ratio"] for r in recs]), 3) if recs else 0.0

        top_reps = sorted(recs, key=lambda r: r["voteup_count"], reverse=True)[:3]
        snippets = [
            {
                "answer_id": r["id"],
                "votes": r["voteup_count"],
                "excerpt": extract_best_snippet(r["content_text"], dim),
            }
            for r in top_reps
        ]

        taxonomy_summary.append(
            {
                "dimension": dim,
                "doc_count": cnt,
                "doc_ratio": round(cnt / n_valid, 4) if n_valid else 0.0,
                "author_count": af_cnt,
                "avg_votes": avg_votes,
                "avg_controversy": avg_controv,
                "representative_excerpts": snippets,
            }
        )
    taxonomy_summary.sort(key=lambda x: x["doc_count"], reverse=True)

    # 汇总双层真残差（Residual Analysis：既未命中 19 维抽象特征，也未命中 4 大事件靶点）
    cog_missed_cnt = sum(1 for r in valid_records if not r["cognitive_tags"])
    cog_covered_ratio = round(1 - (cog_missed_cnt / n_valid), 4) if n_valid else 0.0

    residual_recs = [
        r for r in valid_records if not r["cognitive_tags"] and not r["polarization_subtopics"]
    ]
    res_cnt = len(residual_recs)
    res_authors = len({r["author_uid"] for r in residual_recs})
    res_avg_votes = (
        round(statistics.mean([r["voteup_count"] for r in residual_recs]), 1)
        if residual_recs
        else 0.0
    )
    res_avg_controv = (
        round(statistics.mean([r["controversy_ratio"] for r in residual_recs]), 3)
        if residual_recs
        else 0.0
    )
    top_res_words = unclassified_term_tracker.top_n(25, sort_by="af")
    top_res_samples = [
        {
            "answer_id": r["id"],
            "votes": r["voteup_count"],
            "comments": r["comment_count"],
            "controversy": r["controversy_ratio"],
            "excerpt": re.sub(r"\s+", " ", strip_promo_trailer(r["content_text"]))[:300],
        }
        for r in sorted(residual_recs, key=lambda x: x["voteup_count"], reverse=True)[:15]
    ]

    # 导出双层真残差样本文件（按赞同数降序），方便直接喂给大模型或人工抽检
    with open(OUTPUT_RESIDUAL_FILE, "w", encoding="utf-8") as rf:
        for r in sorted(residual_recs, key=lambda x: x["voteup_count"], reverse=True):
            rf.write(json.dumps(r, ensure_ascii=False) + "\n")

    unclassified_summary = {
        "cognitive_only_missed_count": cog_missed_cnt,
        "cognitive_only_covered_ratio": cog_covered_ratio,
        "true_residual_doc_count": res_cnt,
        "true_residual_doc_ratio": round(res_cnt / n_valid, 4) if n_valid else 0.0,
        "joint_covered_doc_ratio": round(1 - (res_cnt / n_valid), 4) if n_valid else 0.0,
        "author_count": res_authors,
        "avg_votes": res_avg_votes,
        "avg_controversy": res_avg_controv,
        "top_substantive_words": top_res_words,
        "top_voted_excerpts": top_res_samples,
    }

    # 汇总 4 大立场站队细分靶点
    polarization_breakdown = []
    for sub_name, info in subtopic_stats.items():
        recs = info["records"]
        cnt = len(recs)
        af_cnt = len(info["authors"])
        avg_votes = round(statistics.mean([r["voteup_count"] for r in recs]), 1) if recs else 0.0
        avg_controv = round(statistics.mean([r["controversy_ratio"] for r in recs]), 3) if recs else 0.0
        polarization_breakdown.append(
            {
                "subtopic": sub_name,
                "doc_count": cnt,
                "doc_ratio": round(cnt / n_valid, 4) if n_valid else 0.0,
                "author_count": af_cnt,
                "avg_votes": avg_votes,
                "avg_controversy": avg_controv,
            }
        )
    polarization_breakdown.sort(key=lambda x: x["doc_count"], reverse=True)

    # ================= 打印控制台报告 =================
    print("=" * 76)
    print(f"【零、 跨 ID 内容去重审计】（原始去重ID共 {total_raw} 条）")
    print(f"  - 精确内容搬运折叠: {dedup_stats['exact_dup_removed']} 条")
    print(f"  - 高度相似洗稿折叠 (>=0.80): {dedup_stats['near_dup_removed']} 条")
    print(f"  - 矩阵语料打乱重组折叠 (0.45~0.80): {dedup_stats['matrix_remix_removed']} 条")
    print(f"  - 独立内容回答总数: {total_unique} 条（详情见 {AUDIT_DUP_FILE}）")

    print(f"\n【一、 数据清洗漏斗】（独立内容回答: {total_unique} 条）")
    for b_name, cnt in bucket_counter.items():
        print(f"  - {b_name:<18}: {cnt:4d} 条 ({cnt / total_unique:.1%})")

    if valid_records:
        lengths = [r["content_length_no_ws"] for r in valid_records]
        votes = [r["voteup_count"] for r in valid_records]
        total_votes = sum(votes)
        sorted_votes = sorted(votes, reverse=True)
        top_1_cnt = max(1, int(n_valid * 0.01))
        top_5_cnt = max(1, int(n_valid * 0.05))
        top_1_share = sum(sorted_votes[:top_1_cnt]) / total_votes if total_votes else 0
        top_5_share = sum(sorted_votes[:top_5_cnt]) / total_votes if total_votes else 0

        print(f"\n【二、 生态分布与结构相关性】（有效人类样本: {n_valid} 条 | 独立答主: {unique_valid_authors} 人）")
        print(
            f"  - 注意力垄断度: 前 1% ({top_1_cnt}条) 占总赞同 {top_1_share:.1%} | "
            f"前 5% ({top_5_cnt}条) 占总赞同 {top_5_share:.1%}"
        )
        print(f"  - 字数 vs 赞同数 斯皮尔曼相关系数 (rho): {spearman_corr(lengths, votes):.4f}")

        print("\n【三-A、 有效回答 Top 30 高频实词（按独立答主数 AF 排序 | 格式: 词[TF/DF/AF]）】")
        fmt_sub = [f"{x['term']}[{x['tf']}/{x['df']}/{x['af']}]" for x in top_sub_by_af]
        for i in range(0, len(fmt_sub), 5):
            print("  " + "  ".join(fmt_sub[i : i + 5]))

        print("\n【三-B、 高频否定词分布 Top 15（已从停用词保护保留 | 格式: 词[TF/DF/AF]）】")
        fmt_neg = [f"{x['term']}[{x['tf']}/{x['df']}/{x['af']}]" for x in top_neg_words]
        for i in range(0, len(fmt_neg), 5):
            print("  " + "  ".join(fmt_neg[i : i + 5]))

        print("\n【四、 纯净句内邻接双词搭配 Top 25 (Bigram | 格式: 搭配[TF/DF/AF])】")
        fmt_bi = [f"{x['term']}[{x['tf']}/{x['df']}/{x['af']}]" for x in top_bigrams_by_af]
        for i in range(0, len(fmt_bi), 4):
            print("  " + "  ".join(fmt_bi[i : i + 4]))

        print(f"\n【五、 高赞回答 (>={HIGH_VOTE_THRESHOLD}赞) 先验平滑 Log-Odds Z-score (AF>={MIN_AUTHOR_FREQ}, 截断={PER_DOC_TERM_CAP})】")
        print(
            "  "
            + "  ".join(
                [f"{x['term']}(Z={x['z_score']:+.2f}, cTF={x['target_capped_tf']}, AF={x['target_af']})" for x in hv_log_odds]
            )
        )

        print(f"\n【六、 高争议引战回答 (评论/赞同>=0.5) 先验平滑 Log-Odds Z-score (AF>={MIN_AUTHOR_FREQ}, 截断={PER_DOC_TERM_CAP})】")
        print(
            "  "
            + "  ".join(
                [f"{x['term']}(Z={x['z_score']:+.2f}, cTF={x['target_capped_tf']}, AF={x['target_af']})" for x in ct_log_odds]
            )
        )

        print(f"\n【七、 认知水平低特征 19 大维度分布（19维单层覆盖率: {cog_covered_ratio:.1%}）】")
        for item in taxonomy_summary:
            print(
                f"  - {item['dimension']:<16}: {item['doc_count']:3d} 条 ({item['doc_ratio']:5.1%}) | "
                f"独立答主 {item['author_count']:3d} 人 | 均赞 {item['avg_votes']:6.1f} | 争议度 {item['avg_controversy']:.3f}"
            )
        print(
            f"  - [双层均未命中/真残差] : {res_cnt:3d} 条 ({unclassified_summary['true_residual_doc_ratio']:5.1%}) | "
            f"独立答主 {res_authors:3d} 人 | 均赞 {res_avg_votes:6.1f} | 争议度 {res_avg_controv:.3f}"
        )

        print("\n【八、 “立场即认知”投射靶点细分统计（含谐音黑话）】")
        for item in polarization_breakdown:
            print(
                f"  - {item['subtopic']:<28}: {item['doc_count']:3d} 条 ({item['doc_ratio']:5.1%}) | "
                f"独立答主 {item['author_count']:3d} 人 | 均赞 {item['avg_votes']:6.1f} | 争议度 {item['avg_controversy']:.3f}"
            )

        # ================= 双层体系（19维抽象特征 × 4大事件靶点）交叉审计 =================
        only_cog = [r for r in valid_records if r["cognitive_tags"] and not r["polarization_subtopics"]]
        both_layers = [r for r in valid_records if r["cognitive_tags"] and r["polarization_subtopics"]]
        only_pol = [r for r in valid_records if not r["cognitive_tags"] and r["polarization_subtopics"]]
        neither_layer = residual_recs

        def _layer_metrics(recs: list[dict]) -> tuple[int, float, float, float]:
            if not recs:
                return 0, 0.0, 0.0, 0.0
            cnt = len(recs)
            ratio = cnt / n_valid if n_valid else 0.0
            m_votes = round(statistics.mean([r["voteup_count"] for r in recs]), 1)
            m_controv = round(statistics.mean([r["controversy_ratio"] for r in recs]), 3)
            return cnt, ratio, m_votes, m_controv

        quadrants = [
            ("纯抽象特征归因 (仅命中19维)", only_cog),
            ("特征 + 事件双重投射 (两者皆中)", both_layers),
            ("纯事件/阵营靶点投射 (残差转化)", only_pol),
            ("双层未命中真残差 (纯隐喻/生活白描)", neither_layer),
        ]

        print("\n【八-B、 双层体系（抽象特征 × 具体事件靶点）交叉与残差转化审计】")
        for label, q_recs in quadrants:
            q_cnt, q_ratio, q_votes, q_controv = _layer_metrics(q_recs)
            print(
                f"  - {label:<28}: {q_cnt:4d} 条 ({q_ratio:5.1%}) | "
                f"均赞 {q_votes:6.1f} | 争议度 {q_controv:.3f}"
            )

        joint_explained = n_valid - len(neither_layer)
        print(
            f"  >> 双层联合总解释率: {joint_explained} / {n_valid} ({joint_explained / n_valid:.1%}) "
            f"| 从原残差池中转化纯事件判断 {len(only_pol)} 条"
        )

        # 拆解“纯事件/阵营靶点投射”的具体议题去向
        only_pol_breakdown = Counter()
        for r in only_pol:
            for sub in r["polarization_subtopics"]:
                only_pol_breakdown[sub] += 1
        if only_pol_breakdown:
            print("  >> 残差转化去向明细: " + " | ".join(
                f"{k.split(' ')[0]}: {v}条" for k, v in only_pol_breakdown.most_common()))

        print("\n【九、 双层真残差池 Top 25 高频实词（用于发现遗漏的潜在新维度）】")
        fmt_unclass = [f"{x['term']}[{x['tf']}/{x['df']}/{x['af']}]" for x in top_res_words]
        for i in range(0, len(fmt_unclass), 5):
            print("  " + "  ".join(fmt_unclass[i : i + 5]))

    # ================= 生成 Gemini API 投喂包 =================
    gemini_payload = {
        "topic": "认知水平越低的人，有什么特别明显的特征？",
        "corpus_overview": {
            "raw_unique_ids": total_raw,
            "dedup_stats": {
                "exact_removed": dedup_stats["exact_dup_removed"],
                "near_removed": dedup_stats["near_dup_removed"],
                "matrix_remix_removed": dedup_stats["matrix_remix_removed"],
            },
            "valid_human_answers": n_valid,
            "unique_valid_authors": unique_valid_authors,
            "top_1_percent_vote_share": round(top_1_share, 4) if valid_records else 0,
            "top_5_percent_vote_share": round(top_5_share, 4) if valid_records else 0,
            "length_vote_spearman": round(spearman_corr(lengths, votes), 4) if valid_records else 0,
        },
        "top_substantive_words_by_author_freq": top_sub_by_af,
        "top_substantive_words_by_total_freq": top_sub_by_tf,
        "top_negation_words": top_neg_words,
        "top_adjacent_bigrams": top_bigrams_by_af,
        "high_vote_distinctive_terms_zscore": hv_log_odds,
        "controversial_distinctive_terms_zscore": ct_log_odds,
        "cognitive_trait_taxonomy": taxonomy_summary,
        "unclassified_residual_analysis": unclassified_summary,
        "polarization_subtopic_breakdown": polarization_breakdown,
    }

    with open(OUTPUT_GEMINI_PAYLOAD, "w", encoding="utf-8") as gf:
        json.dump(gemini_payload, gf, ensure_ascii=False, indent=2)

    print("=" * 76)
    print(f"已生成清洗后语料: {OUTPUT_CLEANED_FILE}")
    print(f"已生成双层真残差语料: {OUTPUT_RESIDUAL_FILE} (共 {res_cnt} 条)")
    print(f"已生成 Gemini API 结构化分析数据包: {OUTPUT_GEMINI_PAYLOAD}")


if __name__ == "__main__":
    main()