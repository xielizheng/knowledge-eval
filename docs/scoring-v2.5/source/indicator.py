"""
指标计算器（IndicatorCalculator）—— 知识库问答质量 v2.5 公开版

配套 evaluator.py，默认不上传任何数据。配置方法见同目录 README.md。
消费 evaluate() 返回值里的：
  - overall ∈ {-1, 0, 1, null} / label / aggregate_confidence / confidence
  - per_grader: {link_validity, intent_match, answer_completeness, faithfulness,
                 structure_ux, context_relevance, context_consistency}
  - per_doc_labels（context_relevance 平铺，供 Precision@K/MRR/召回噪声率）
  - faithfulness_claims（顶层轻量版，供可追溯率）
  - Q / A / trace_id / group_id / pin / user / human_correctness / eval_mode
  - overall_matches_human（数据集含 human_overall 时才有）
  - grader_models

产出一份完整评测报告，结构自上而下（对齐设计文档 §3.3 呈现纪律）：
  1. 顶部报告口径提示条（不含正确性 + 无效样本数；v2 评分说明）
  2. KPI 一排 5 卡：优质率 / faithfulness -1 率 /
                   必答点缺失率 / 召回噪声率 / 可追溯率
  3. 三值分布 donut + 各维度 -1 率横条
  4. 召回质量摘要卡（P@K/MRR/矛盾率/suspect_faithful_pass）+ Meta Eval 一致性
  5. judge 健康度分维度分档（-1 precision，对齐 §6.3 校准门槛）
  6. 快照流水 + per-case 展开面板（7 grader 卡 + faithfulness 逐 claim + 召回逐篇）

v2.5 评分标准（分值由评估器给出，本脚本不重算）：
  - 必答组选答：query 类型 = 基础概念和规则介绍 → 必答1（1.1-2.3 六选一）；
    系统操作 → 必答1 + 必答2（3.1/3.2 二选一）；任一必答组未满足 → 0 分
  - 忠实度优先判断完全支持的断言占比。达到 35% 得 1，低于 35% 且有严格类不支持
    得 -1，其余得 0。部分支持不折算。报告读取实际评分版本、阈值与判定顺序。

executionMode = CODE_GRADER，平台按数据集全量调用一次
  IndicatorCalculator().calculate(data_list)

只使用经过授权的数据和存储服务。导出的明细包括提问、答案、召回证据等内容。
"""

import html as _html
import json
import os
import re
import tempfile
import time
from pathlib import Path

try:
    import requests
except ImportError:
    requests = None


# ============================================================================
# OSS 上传配置
# ============================================================================
# 默认不开启远程上传，配置后请注意访问范围。
OSS_UPLOAD_URL = os.getenv("KB_OSS_UPLOAD_URL", "").strip()
OSS_BUCKET = os.getenv("KB_OSS_BUCKET", "").strip()
OSS_KEY_PREFIX = os.getenv("KB_OSS_KEY_PREFIX", "kb-eval").strip().strip("/") or "kb-eval"
OSS_VIEW_PREFIX = os.getenv("KB_OSS_VIEW_PREFIX", "").strip()

EVALUATOR_FLAG = None


# ============================================================================
# 常量层
# ============================================================================

# per-case overall 分桶（kb-grader.py 返回 label 与之对齐）
OVERALL_PASS = 1        # label = "pass"
OVERALL_ACCEPTABLE = 0  # label = "acceptable"
OVERALL_REJECT = -1     # label = "reject"
OVERALL_NULL = None     # label = "grader_failed"（进人工）

# 无效 / 异常（不进准入分母）
LABEL_INVALID = "invalid"
LABEL_ERROR = "error"
LABEL_GRADER_FAILED = "grader_failed"
LABEL_UNPARSED = "unparsed"

# 参与准入分母的样本：overall ∈ {-1, 0, 1}
DROPPED_LABELS = {LABEL_INVALID, LABEL_ERROR, LABEL_GRADER_FAILED, LABEL_UNPARSED}

# 视为 badcase（overall != 1 且非 dropped）
BADCASE_OVERALL = {OVERALL_REJECT, OVERALL_ACCEPTABLE}

# 7 个 grader 的 flag / 类型 / 中文名（对齐设计文档 §4.1）
GATE_GRADERS = ["faithfulness", "intent_match", "answer_completeness", "link_validity"]
SCORE_GRADERS = ["structure_ux"]
DIAGNOSTIC_GRADERS = ["context_relevance", "context_consistency"]
ALL_GRADERS = GATE_GRADERS + SCORE_GRADERS + DIAGNOSTIC_GRADERS
MINUS_ONE_GRADERS = GATE_GRADERS + SCORE_GRADERS  # 参与 -1 率统计的 5 维

_GRADER_ZH = {
    "faithfulness":        "忠实度",
    "intent_match":        "答案相关性",
    "answer_completeness": "完整性",
    "link_validity":       "链接有效性",
    "structure_ux":        "表达体验",
    "context_relevance":   "召回相关性",
    "context_consistency": "召回一致性",
}
_GRADER_TYPE_ZH = {
    "faithfulness":        "Gate",
    "intent_match":        "Gate",
    "answer_completeness": "Gate",
    "link_validity":       "Gate",
    "structure_ux":        "Score",
    "context_relevance":   "诊断",
    "context_consistency": "诊断",
}

# overall label → 中文语义
_OVERALL_LABEL_ZH = {
    "pass":           "通过",
    "acceptable":     "可接受待优化",
    "reject":         "不可接受",
    "grader_failed":  "判定失败",
    "invalid":        "数据无效",
    "error":          "评测异常",
    "unparsed":       "评估结果解析失败",
}
_OVERALL_LABEL_CLASS = {
    "pass":           "ok",
    "acceptable":     "warn",
    "reject":         "err",
    "grader_failed":  "void",
    "invalid":        "void",
    "error":          "void",
    "unparsed":       "void",
}

# 置信度中文语义化
_CONF_ZH = {"high": "高置信", "mid": "中置信", "low": "低置信"}
_CONF_ZH_SHORT = {"high": "高", "mid": "中", "low": "低"}

# 诊断阈值
PRECISION_K = 3                   # Precision@K 的 K（对齐设计文档 B.5)
SUSPECT_SIM_THRESHOLD = 0.5       # §B.8 mean_evidence_sim 低于此判为可疑


# ============================================================================
# 指标含义 & 计算口径字典 —— 供报告 UI 的悬浮问号 (?) 展示
# ----------------------------------------------------------------------------
# 结构: name → {desc: 一句话含义, formula: 计算口径, note?: 可选补充}
# 命中优先级: 完全一致 name → 前缀匹配 (如"忠实度 -1 率" 命中 "忠实度")
# 新增指标时,把 name 加进来即可,渲染层会自动挂 tooltip。
# ============================================================================
_METRIC_DEFS = {
    "优质率 pass_rate": {
        "desc": "评测通过率 (overall = 1 的 case 占比)",
        "formula": "分子: overall=1 的 case 数; 分母: 有效样本 (排除 invalid / grader_failed / error)",
        "note": "北极星指标·可自动评维度; 不含业务规则正确性 (正确性需 golden 交人工抽检)",
    },
    "忠实度 -1 率": {
        "desc": "忠实度得分为 -1 的样本占比",
        "formula": "分子: faithfulness.score == -1; 分母: 参与 faithfulness 判定的 case 数",
        "note": (
            "支持率按完全支持的断言数除以全部断言数计算，部分支持不折算。"
            "采用达标优先时，只有支持率不足且存在严格类不支持才判 -1。实际口径见报告顶部和单题详情。"
        ),
    },
    "答非所问 -1 率": {
        "desc": "AI 回答完全跑题 / 未回答的占比",
        "formula": "分子: intent_match.score == -1; 分母: 参与 intent_match 判定的 case 数",
        "note": "v2 标准: 未回答/部分回答均判 0 (未包含必答点), 不再判 -1, 该率恒为 0",
    },
    # 别名: 报告 -1 率横条用 _GRADER_ZH 的名字 (答案相关性), 与"答非所问"同义
    "答案相关性 -1 率": {
        "desc": "AI 回答完全跑题 / 未回答的占比 (答非所问)",
        "formula": "分子: intent_match.score == -1; 分母: 参与 intent_match 判定的 case 数",
        "note": "v2 标准: 未回答/部分回答均判 0 (未包含必答点), 不再判 -1, 该率恒为 0",
    },
    "漏答 -1 率": {
        "desc": "AI 回答未覆盖 query 中必答子问的占比",
        "formula": "分子: answer_completeness.score == -1; 分母: 参与 completeness 判定的 case 数",
        "note": "v2 标准: 必答组未满足判 0 (missing_required), 不再判 -1, 该率恒为 0; 缺失率看「必答点缺失率」",
    },
    # 别名: _GRADER_ZH 用"完整性"
    "完整性 -1 率": {
        "desc": "AI 回答未覆盖 query 中必答子问的占比 (漏答)",
        "formula": "分子: answer_completeness.score == -1; 分母: 参与 completeness 判定的 case 数",
        "note": "v2 标准: 必答组未满足判 0 (missing_required), 不再判 -1, 该率恒为 0; 缺失率看「必答点缺失率」",
    },
    "必答点缺失率": {
        "desc": "AI 回答未满足必答组的占比 (v2 核心指标)",
        "formula": "分子: answer_completeness.score == 0; 分母: 参与 completeness 判定的 case 数",
        "note": (
            "v2 标准: 分组选答 — 基础概念和规则介绍 必答1(1.1-2.3 六选一), "
            "系统操作 追加 必答2(3.1/3.2 二选一); 任一必答组内无「覆盖」项 → 0 分"
        ),
    },
    "链接失效 -1 率": {
        "desc": "输出链接经验证全部失效的样本占比",
        "formula": "链接有效性得 -1 的样本数除以参与该项判定的样本数",
        "note": "未验证的链接默认有效。验证覆盖全部输出链接且全部失效时判 -1。",
    },
    # 别名: _GRADER_ZH 用"链接有效性"
    "链接有效性 -1 率": {
        "desc": "输出链接经验证全部失效的样本占比",
        "formula": "链接有效性得 -1 的样本数除以参与该项判定的样本数",
        "note": "未验证的链接默认有效。验证覆盖全部输出链接且全部失效时判 -1。",
    },
    "表达体验 -1 率": {
        "desc": "AI 回答结构/术语/长度评分过低的占比",
        "formula": "分子: structure_ux.score == -1; 分母: 参与 structure_ux 判定的 case 数",
        "note": "v2 标准: 表达问题不属于「错误」, 最低判 0, 该率恒为 0",
    },
    "召回噪声率": {
        "desc": "召回集里不相关文档的占比 (越低越好)",
        "formula": "分子: per_doc_labels.label == 不相关 的篇数汇总; 分母: 全部召回篇数汇总",
        "note": "诊断维度,不参与 overall",
    },
    f"Precision@{PRECISION_K}": {
        "desc": f"召回 top-{PRECISION_K} 里相关文档的占比",
        "formula": f"每 case: top-{PRECISION_K} 中 label==相关 的篇数 / {PRECISION_K}; 再对所有 case 求均值",
        "note": "召回<K 时缺位视为不相关",
    },
    "MRR": {
        "desc": "首个相关文档的倒数排名均值 (越高越好, 上限 1.0)",
        "formula": "每 case: 1 / 首个 label==相关 的 rank; 无相关则记 0; 对全部 case 取均值",
        "note": "诊断维度",
    },
    "召回矛盾率": {
        "desc": "召回集内多篇文档相互矛盾的 case 占比",
        "formula": "分子: context_consistency.label ∈ {部分矛盾, 完全矛盾}; 分母: 有召回的 case 数",
        "note": "诊断维度",
    },
    "可追溯率 traceable": {
        "desc": "claim 能挂到具体 evidence_doc 的占比 (越高越好)",
        "formula": "每题计算可追溯断言数除以全部断言数，再对有断言的有效样本取均值。",
        "note": "有召回文档编号时，证据编号必须匹配。历史数据未保存召回编号时仅检查证据编号是否非空。此项不改变总分。",
    },
    "可疑忠实通过": {
        "desc": "faithfulness=1 但存在盲区信号的 case 数 (§B.8 只报不判)",
        "formula": (
            "faithfulness.score == 1 且命中任一: (a) mean_evidence_sim < 0.5 相似度低 "
            "(b) 支持证据全落在单一 doc (孤证) (c) context_consistency 判矛盾"
        ),
        "note": "诊断维度,不影响 overall; 提示人工复核",
    },
    "Meta Eval · overall 一致率": {
        "desc": "自动评的 overall 与人工 human_overall 完全一致的占比",
        "formula": "分子: overall == human_overall 的 case 数; 分母: 数据集自带 human_overall 的 case 数",
        "note": "judge 健康度; 用于校准 judge 与人审基线的漂移",
    },
}


def _get_metric_def(name):
    """按 name 完全匹配, 未命中则做前缀匹配。返回 dict 或 None。"""
    if not name:
        return None
    if name in _METRIC_DEFS:
        return _METRIC_DEFS[name]
    for key, val in _METRIC_DEFS.items():
        if name.startswith(key) or key.startswith(name):
            return val
    return None


def _metric_help_html(name):
    """给指标 label 挂个 ? 图标 + 悬浮 tooltip。未在 _METRIC_DEFS 里的返回空串。"""
    d = _get_metric_def(name)
    if not d:
        return ""
    tip_parts = []
    if d.get("desc"):
        tip_parts.append(f'<div class="mtip-desc">{_esc(d["desc"])}</div>')
    if d.get("formula"):
        tip_parts.append(
            f'<div class="mtip-row"><span class="mtip-k">计算口径</span>'
            f'<span class="mtip-v">{_esc(d["formula"])}</span></div>'
        )
    if d.get("note"):
        tip_parts.append(
            f'<div class="mtip-row"><span class="mtip-k">备注</span>'
            f'<span class="mtip-v">{_esc(d["note"])}</span></div>'
        )
    tip_body = "".join(tip_parts)
    return (
        f'<span class="mhelp" tabindex="0" aria-label="{_esc(name)} 指标说明">'
        f'<span class="mhelp-icon" aria-hidden="true">?</span>'
        f'<span class="mtip" role="tooltip">{tip_body}</span>'
        f'</span>'
    )


# ─── 列/字段说明字典 (给表格表头 / 图例项挂 tooltip 用) ────────────────────
# key 用列/字段的英文名或中文短语, 完全匹配即挂 tooltip。
# 结构: {name: 说明文本}  单行说明, 悬浮气泡里显示一段就够。
_COLUMN_DEFS = {
    # faithfulness 逐 claim 表
    "id": "claim 唯一编号 (c1, c2, ...); 由 LLM 切分回复后自增",
    "claim 文本": "AI 回复被切成的一个原子事实陈述; 幻觉判定的最小单位",
    "label": "该 claim 是否被召回上下文支持: 支持 / 部分支持 / 不支持",
    "evidence_doc": "支撑该 claim 的召回篇 doc_id; 无支持则为空",
    "sim": "claim.text 与 evidence 篇 content 的余弦相似度 (0-1, 越高越贴合); 未挂 evidence 或 embedding 未配置显示 -",
    "evidence 原文": "LLM 抓取的支持片段 + 命中 chunk 全文, 供人审逐条核对",
    # context_relevance 逐篇
    "排名": "该文档在召回列表里的 rank (从 1 开始; 数字越小说明检索得分越靠前)",
    "doc_id": "召回篇的唯一编号; 优先取评估器归一化后的 doc_id, 否则用下标/来源名兜底",
    # answer_completeness 子问覆盖
    "子问": "从 query 拆出的子问文本; 单问题时退化为整问",
    "覆盖": "AI 回答是否覆盖该子问: 覆盖 / 部分覆盖 / 未覆盖",
    "覆盖理由": "LLM 判定覆盖标签时给的一句话理由 (最长 120 字)",
    # 快照流水表
    "#": "case 在数据集里的序号 (跟 snapshot 顺序一致)",
    "Trace": "trace_id (定位召回/生成链路时用)",
    "用例分类": "数据集用例类型: standard 标准 / edge 模糊 / negative 反例 / permission 权限 (元数据, 不参与打分)",
    "User": "用户 pin/erp; 无则显示 -",
    "Query": "用户提问原文",
    "Answer": "AI 实际回复原文",
    "Gate 判定（4 项）": "4 个一票否决 grader 的 score 徽标: link_validity / intent_match / answer_completeness / faithfulness",
    "Gate 判定(4 项)": "4 个一票否决 grader 的 score 徽标: link_validity / intent_match / answer_completeness / faithfulness",
    "Overall": "case 级最终判定: pass / acceptable / reject / grader_failed / invalid",
    "置信": "aggregate_confidence (一期占位 pending; 二期启用采样一致性后按 high/mid/low 走)",
    # 召回原文 chunks
    "rank": "该 chunk 在召回列表的排名 (数字越小越靠前)",
    "分类": "chunk 内容类型: 概念 / 规则 / 系统操作 / 帮助 / 其他 (评估器启发式打, 供快速识别 chunk 类型; 不参与打分)",
    # faithfulness 严格性 / 输出链接列表
    "分类/严格性": (
        "分类徽标 + 严格性徽标。严格=规则条款(2.2)/操作入口路径(3.1)/前提步骤权限(3.2)类陈述, "
        "严格类缺少明确依据时标记为「不支持」。达标优先时，严格类不支持仅在支持率低于门槛时触发 -1。"
    ),
    "输出链接列表": (
        "AI 回答中输出的全部 URL 明细。有链接验证结果时展示实测状态(有效/失效), "
        "无验证结果时按 v2 默认有效展示"
    ),
}


def _help_icon(name, override_html=None):
    """给任意 label / 表头挂一个 ? 图标 + tooltip。

    命中优先级:
      1. override_html: 直接把这段 HTML 作为 tooltip 内容 (调用侧自定义文案)
      2. _METRIC_DEFS 里的完整 desc/formula/note 结构 (走 _metric_help_html)
      3. _COLUMN_DEFS 里的单行说明
    都未命中返回空串 (不打扰)。
    """
    if override_html:
        return (
            f'<span class="mhelp" tabindex="0" aria-label="{_esc(name)} 说明">'
            f'<span class="mhelp-icon" aria-hidden="true">?</span>'
            f'<span class="mtip" role="tooltip">{override_html}</span>'
            f'</span>'
        )
    if _get_metric_def(name):
        return _metric_help_html(name)
    col_def = _COLUMN_DEFS.get(name)
    if col_def:
        return (
            f'<span class="mhelp" tabindex="0" aria-label="{_esc(name)} 说明">'
            f'<span class="mhelp-icon" aria-hidden="true">?</span>'
            f'<span class="mtip" role="tooltip">'
            f'<div class="mtip-desc">{_esc(col_def)}</div>'
            f'</span></span>'
        )
    return ""


# ============================================================================
# 召回片段分类 —— 概念 / 规则 / 系统操作 / 帮助 / 其他
# ----------------------------------------------------------------------------
# 用启发式规则给每个 chunk 打分类, 供报告"参考原始召回 chunks"表增加分类列。
# 判定顺序: 系统操作 > 规则 > 帮助 > 概念 > 其他 (先判特征最鲜明的)
# 特征词命中 title/content 前 400 字, 命中≥1 即算; 命中数最多的类别胜出。
# 判不出时兜底"其他"。
# ============================================================================
_CHUNK_CAT_PATTERNS = [
    ("系统操作", [
        "点击", "进入", "打开", "选择", "登录", "填写", "提交", "菜单", "入口",
        "路径", "选项卡", "按钮", "页面", "跳转", "如何操作", "怎么操作",
        "操作步骤", "使用步骤", "操作指南", "上传", "下载", "导出", "导入", "编辑",
    ]),
    ("规则", [
        "规则", "规定", "要求", "必须", "禁止", "不允许", "不得", "限制", "上限",
        "下限", "阈值", "标准", "红线", "违规", "处罚", "扣分", "冻结", "驳回",
        "审核标准", "准入", "资质",
    ]),
    ("帮助", [
        "FAQ", "常见问题", "咨询", "客服", "工单", "帮助", "反馈", "问题反馈",
        "答疑", "求助", "联系", "找谁", "找不到", "报错", "报错处理", "解决办法",
        "解决方案", "无法", "失败", "异常",
    ]),
    ("概念", [
        "是指", "定义", "含义", "解释", "指的是", "又称", "全称", "简称",
        "所谓", "概念", "介绍", "释义", "术语", "什么是",
    ]),
]


def _classify_chunk(title, content):
    """把召回片段分类到 概念/规则/系统操作/帮助/其他 之一。

    判据: title + content 前 400 字里各类特征词命中数; 最多者胜。
    并列/都为 0 → 其他。
    """
    text = (str(title or "") + " " + str(content or "")[:400]).lower()
    best_cat = "其他"
    best_hits = 0
    for cat, kws in _CHUNK_CAT_PATTERNS:
        hits = sum(1 for kw in kws if kw.lower() in text)
        if hits > best_hits:
            best_hits = hits
            best_cat = cat
    return best_cat


_CHUNK_CAT_STYLE = {
    "概念":     ("#e0f2fe", "#0369a1"),   # 蓝
    "规则":     ("#fef3c7", "#a16207"),   # 黄
    "系统操作": ("#dcfce7", "#166534"),   # 绿
    "帮助":     ("#fce7f3", "#a21caf"),   # 粉
    "其他":     ("#f1f5f9", "#475569"),   # 灰
}


def _conf_zh(level, short=False):
    key = str(level or "").strip().lower()
    if short:
        return _CONF_ZH_SHORT.get(key, "-")
    return _CONF_ZH.get(key, key or "-")


# ============================================================================
# 数据提取工具（复用 router-metrics 模式）
# ============================================================================

def _first_evaluator_payload(evaluator_result):
    """兼容多评估器场景。优先按 EVALUATOR_FLAG 取；取不到时退化到第一个非空 flag。"""
    if not isinstance(evaluator_result, dict) or not evaluator_result:
        return None
    if EVALUATOR_FLAG and EVALUATOR_FLAG in evaluator_result:
        return evaluator_result.get(EVALUATOR_FLAG)
    for v in evaluator_result.values():
        if isinstance(v, dict):
            return v
    return None


def _extract_inner_result(item):
    """从一条 data 里提取评估器最内层的 dict（evaluate() return 的那个）。"""
    evaluator_result = item.get("evaluatorResult")
    payload = _first_evaluator_payload(evaluator_result)
    if not isinstance(payload, dict):
        return None
    inner = payload.get("result")
    if isinstance(inner, dict):
        return inner
    if "overall" in payload or "per_grader" in payload:
        return payload
    return None


# 平台可能把用例元数据平铺在 item 顶层，也可能嵌套在 extra.datasets
_CASE_META_FIELDS = (
    "trace_id", "traceId",
    # caixiao 平台上 trace id 可能叫 aiTraceId / item_id（对齐 fatal_failure_calculator 的提取顺序）
    "aiTraceId", "ai_trace_id", "item_id", "itemId",
    "group_id", "groupId",
    "category",
    "Q", "query", "A", "answer",
    "human_correctness", "humanCorrectness",
    "human_overall", "humanOverall",
    "user", "userName", "pin",
    "eval_mode",
    "case_id", "caseId",
)


def _merged_case_meta(item, extra):
    """合并用例元数据：extra.datasets（数据集原始字段）为底，extra 平铺字段覆盖，
    item 顶层字段补空缺。返回一个 dict 视图。"""
    meta = {}
    datasets = extra.get("datasets") if isinstance(extra, dict) else None
    if isinstance(datasets, dict):
        for k, v in datasets.items():
            if v not in (None, ""):
                meta[k] = v
    if isinstance(extra, dict):
        for k, v in extra.items():
            if k == "datasets" or v in (None, ""):
                continue
            meta[k] = v
    for k in _CASE_META_FIELDS:
        if k in meta:
            continue
        v = item.get(k)
        if v not in (None, ""):
            meta[k] = v
    return meta


def _safe_percent(numerator, denominator, ndigits=2):
    if not denominator:
        return 0.0
    return round(numerator * 100.0 / denominator, ndigits)


def _safe_ratio(numerator, denominator, ndigits=4):
    if not denominator:
        return 0.0
    return round(numerator / denominator, ndigits)


def _safe_mean(values, ndigits=4):
    if not values:
        return 0.0
    return round(sum(values) / len(values), ndigits)


def _traceable_ratio(claims, retrieved_context):
    """有召回编号时校验引用。兼容没有保留召回编号的旧报告。"""
    def _doc_id(value):
        text = "" if value is None else str(value).strip()
        return "" if text.lower() in ("none", "null") else text

    doc_ids = {
        _doc_id(doc.get("doc_id"))
        for doc in retrieved_context if isinstance(doc, dict)
    }
    doc_ids.discard("")
    matches = 0
    for claim in claims:
        if not isinstance(claim, dict):
            continue
        evidence_id = _doc_id(claim.get("evidence_doc_id"))
        if evidence_id and (not doc_ids or evidence_id in doc_ids):
            matches += 1
    return matches / len(claims) if claims else 0.0


def _faithfulness_rule(faith):
    """仅解释评估器实际记录的规则，不用本脚本的默认版本推断历史分数。"""
    meta = faith.get("meta") or {}
    threshold = meta.get("pass_threshold")
    if type(threshold) in (int, float) and 0 <= threshold <= 1:
        pct = f"{threshold * 100:g}%"
        if meta.get("score_policy") == "support_rate_first":
            return (f"支持率≥{pct}优先判1，低于{pct}且有严格类不支持判-1，"
                    "其余判0。部分支持不折算。")
        return f"通过门槛为{pct}，判定顺序以评估器为准。"
    return "未记录通过门槛，以原始评估结果为准。"


def _overall_value(value):
    """统一人工分与自动分的三档取值，避免 0、0.0 和 "0" 在 CSV 对照中被视为不同。"""
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return None
    return int(number) if number in (-1, 0, 1) else None


def _faithfulness_report_note(rows):
    """不同版本混用时保留逐行元数据，避免把整份报告描述成同一规则。"""
    settings = set()
    for row in rows:
        faith = (row.get("per_grader_full") or {}).get("faithfulness")
        if not isinstance(faith, dict):
            continue
        version = (faith.get("meta") or {}).get("prompt_version") or ""
        settings.add((str(version), _faithfulness_rule(faith)))
        if len(settings) > 1:
            return "忠实度含多种版本或口径，具体规则见每题的忠实度明细。"
    if not settings:
        return "无忠实度评分记录。"
    version, rule = settings.pop()
    return f"忠实度（{version}）{rule}" if version else f"忠实度{rule}"


# 视为「缺失」的值：None / 空串 / 评估器与数据集约定的占位符 "-"
_MISSING_TOKENS = ("", "-", "null", "None", "nan")


def _first_present(*values):
    """按优先级取第一个有效值，用于透传字段的多来源兜底。

    与 `a or b` 的区别：0 / False 是有效值（intent_flag 可能为 0），
    不会被跳过；仅 None、空串、"-" 等占位符视为缺失。
    """
    for v in values:
        if v is None:
            continue
        if isinstance(v, str) and v.strip() in _MISSING_TOKENS:
            continue
        return v
    return ""


def _extract_intent_fields(inner_safe, case_meta, item, req):
    """抽取 query 意图三字段（intent_flag / intent_confidence / intent_reason）。

    来源优先级：评估器透传（方案B 已把数据集字段带回 annotation）>
    数据集元数据（extra.datasets / extra 平铺）> item 顶层 > request。
    缺省返回空串，保证报表导出列结构稳定。
    """
    def _pick(key, *aliases):
        # 来源优先于别名：同一个来源内先试主键再试别名，再退到下一个来源
        cands = (key,) + aliases
        return _first_present(*(
            src.get(k)
            for src in (inner_safe, case_meta, item, req) if isinstance(src, dict)
            for k in cands
        ))

    return (
        _pick("intent_flag", "intentFlag"),
        _pick("intent_confidence", "intentConfidence"),
        _pick("intent_reason", "intentReason"),
    )


# ============================================================================
# result_info 结构化条目（前端评测记录页展示用）
# ============================================================================

def _build_result_info_entry(
    label, overall, score, query, answer,
    per_grader_summary, aggregate_confidence, confidence,
    reason, faithfulness_claims=None, per_doc_labels=None,
    grader_models=None, trace_id="", group_id="",
    human_correctness="", human_overall=None, user="",
    overall_matches_human=None, eval_mode="", category="",
):
    label_zh = _OVERALL_LABEL_ZH.get(label, label)
    is_pass = overall == OVERALL_PASS
    score_100 = round(float(score or 0.0) * 100) if score is not None else 0
    grader_models = grader_models or {}
    primary_model = next((v for v in grader_models.values() if v), "")
    entry = {
        "total_score": {
            "score": score_100,
            "description": f"{label_zh} · {reason[:100]}" if reason else label_zh,
        },
        "label": label,
        "labelZh": label_zh,
        "passed": is_pass,
        "overall": overall,
        "score": score_100,
        "aggregate_confidence": aggregate_confidence or "",
        "confidence": confidence,
        "per_grader": per_grader_summary or {},
        "faithfulness_claims": faithfulness_claims or [],
        "per_doc_labels": per_doc_labels or [],
        "reason": reason or "",
        "query": query or "",
        "extra": answer or "",
        "grader_models": grader_models,
        "judge_model_summary": primary_model,
        "eval_mode": eval_mode or "",
        "trace_id": trace_id or "",
        "group_id": group_id or "",
        "category": category or "",
        "user": user or "",
        "human_correctness": human_correctness or "",
        "skill_report_url": "",
    }
    if human_overall is not None and str(human_overall).strip() != "":
        entry["human_overall"] = human_overall
    if overall_matches_human is not None:
        entry["overall_matches_human"] = bool(overall_matches_human)
    return entry


# ============================================================================
# IndicatorCalculator
# ============================================================================

class IndicatorCalculator:
    """知识库问答质量指标计算器 —— 产出一份完整评测报告。"""

    def calculate(self, data_list):
        total_count = len(data_list)

        # ---------- 累加桶 ----------
        # overall 三值分布 + dropped 计数
        overall_counts = {OVERALL_PASS: 0, OVERALL_ACCEPTABLE: 0, OVERALL_REJECT: 0}
        dropped_by_label = {lb: 0 for lb in DROPPED_LABELS}
        # 各维度 -1 计数（分母 = 该维度参与合成的样本数）
        minus_one_counts = {g: 0 for g in MINUS_ONE_GRADERS}
        grader_denom = {g: 0 for g in MINUS_ONE_GRADERS}   # 该 grader 出过分的样本数
        # v2：必答点缺失（answer_completeness.score == 0）计数
        comp_missing = {"count": 0, "denom": 0}
        # 置信度分布（仅在参与准入分母的样本内统计）
        conf_counts = {"high": 0, "mid": 0, "low": 0}
        # 诊断累加
        traceable_rates = []          # per case claim 有 evidence 占比
        recall_noise_rates = []       # per case 不相关篇 / 总篇
        precision_at_k_vals = []
        reciprocal_ranks = []
        consistency_labels = {"一致": 0, "部分矛盾": 0, "完全矛盾": 0}
        consistency_denom = 0
        # §B.8 可疑忠实通过
        suspect_faithful_pass = {
            "denom_faithful_pass": 0,        # 分母：faithfulness==1 的 case 数
            "low_sim": 0,                    # mean_evidence_sim < τ
            "single_doc_evidence": 0,        # 孤证
            "context_contradiction": 0,      # 召回矛盾
            "any": 0,                        # 任一命中
        }
        # Meta Eval
        meta_overall_denom = 0
        meta_overall_agree = 0
        meta_grader_denom = {g: 0 for g in GATE_GRADERS}
        meta_grader_agree = {g: 0 for g in GATE_GRADERS}
        # snapshot 快照流水
        snapshot_rows = []
        # 前端 label 回写 + badcase 下钻
        result_info = {}
        badcase_list = []
        parse_missing = 0

        for case_index, item in enumerate(data_list, start=1):
            result_id = item.get("resultId")
            inner = _extract_inner_result(item)
            inner_safe = inner or {}
            req = item.get("request") or {}
            resp = item.get("response") or {}
            extra = item.get("extra") or {}
            if isinstance(extra, str):
                try:
                    extra = json.loads(extra)
                except (ValueError, TypeError):
                    extra = {}
            if not isinstance(extra, dict):
                extra = {}
            # 用例元数据可能在 extra.datasets / extra / item 顶层 → 合并视图
            case_meta = _merged_case_meta(item, extra)

            query_text = (
                inner_safe.get("Q") or inner_safe.get("query")
                or case_meta.get("Q") or case_meta.get("query")
                or req.get("query") or req.get("Q") or ""
            )
            answer_text = (
                inner_safe.get("A") or inner_safe.get("answer")
                or resp.get("answer") or case_meta.get("A") or case_meta.get("answer") or ""
            )
            trace_id = (
                inner_safe.get("trace_id") or inner_safe.get("traceId")
                or inner_safe.get("aiTraceId") or inner_safe.get("ai_trace_id")
                or inner_safe.get("item_id") or inner_safe.get("itemId")
                or case_meta.get("trace_id") or case_meta.get("traceId")
                or case_meta.get("aiTraceId") or case_meta.get("ai_trace_id")
                or case_meta.get("item_id") or case_meta.get("itemId") or ""
            )
            # 用例分类标签：standard 标准 / edge 模糊 / negative 反例 / permission 权限
            category = str(case_meta.get("category") or "").strip()
            group_id = (
                inner_safe.get("group_id") or inner_safe.get("groupId")
                or case_meta.get("group_id") or case_meta.get("groupId") or ""
            )
            human_correctness = (
                inner_safe.get("human_correctness") or inner_safe.get("humanCorrectness")
                or case_meta.get("human_correctness") or case_meta.get("humanCorrectness") or ""
            )
            # 0 是有效人工分，不可用 or 跳过。
            human_overall = _first_present(
                inner_safe.get("human_overall"), inner_safe.get("humanOverall"),
                case_meta.get("human_overall"), case_meta.get("humanOverall"),
                item.get("human_overall"), item.get("humanOverall"),
            )
            human_overall = _overall_value(human_overall)
            user_name = (
                inner_safe.get("user") or inner_safe.get("userName")
                or case_meta.get("user") or case_meta.get("userName")
                or item.get("user") or item.get("userName")
                or inner_safe.get("pin")
                or case_meta.get("pin") or item.get("pin") or ""
            )
            eval_mode = str(inner_safe.get("eval_mode") or "").strip().lower()
            # query 意图三字段：数据集自带 → 评估器透传，导出 CSV 时单独成列
            intent_flag, intent_confidence, intent_reason = _extract_intent_fields(
                inner_safe, case_meta, item, req,
            )

            # ---------- 解析失败 ----------
            if inner is None:
                parse_missing += 1
                dropped_by_label[LABEL_UNPARSED] += 1
                if result_id is not None:
                    result_info[result_id] = _build_result_info_entry(
                        label=LABEL_UNPARSED, overall=None, score=None,
                        query=query_text, answer=answer_text,
                        per_grader_summary={}, aggregate_confidence="", confidence=0.0,
                        reason="评估器结果解析失败（evaluatorResult 缺失或格式异常）",
                        trace_id=trace_id, group_id=group_id,
                        human_correctness=human_correctness, human_overall=human_overall,
                        user=user_name, category=category,
                    )
                snapshot_rows.append(self._snapshot_row_unparsed(
                    case_index, result_id, trace_id, group_id, user_name,
                    human_correctness, human_overall, query_text, answer_text,
                    category=category,
                    intent_flag=intent_flag,
                    intent_confidence=intent_confidence,
                    intent_reason=intent_reason,
                ))
                continue

            label = str(inner.get("label", "")).strip().lower()
            overall = _overall_value(inner.get("overall"))
            per_grader = inner.get("per_grader") or {}
            aggregate_confidence = str(inner.get("aggregate_confidence", "")).strip().lower()
            confidence = float(inner.get("confidence") or 0.0)
            score = inner.get("score")
            reason = inner.get("reason") or ""
            grader_models = inner.get("grader_models") or {}
            per_doc_labels = inner.get("per_doc_labels") or []
            faithfulness_claims = (inner.get("faithfulness_claims")
                                   or (per_grader.get("faithfulness") or {}).get("claims")
                                   or [])
            overall_matches_human = (overall == human_overall
                                     if overall is not None and human_overall is not None else None)
            # 归一化后的召回原文（评估器已挂顶层，供展开面板渲染 chunk 全文）
            retrieved_context = inner.get("retrieved_context") or []

            # per-grader 摘要（供 result_info 与快照展开面板）
            per_grader_summary = self._summarize_per_grader(per_grader)

            # ---------- 分桶 ----------
            in_denom = overall in overall_counts   # {-1, 0, 1}
            if in_denom:
                overall_counts[overall] += 1
                # 置信度分布
                if aggregate_confidence in conf_counts:
                    conf_counts[aggregate_confidence] += 1
                else:
                    conf_counts["low"] += 1
                # 各维度 -1 率
                for g in MINUS_ONE_GRADERS:
                    gr = per_grader.get(g)
                    if not isinstance(gr, dict):
                        continue
                    if gr.get("score") is not None:
                        grader_denom[g] += 1
                        if gr.get("score") == -1:
                            minus_one_counts[g] += 1
                # v2：必答点缺失率（completeness.score == 0）
                ac_gr = per_grader.get("answer_completeness")
                if isinstance(ac_gr, dict) and ac_gr.get("score") is not None:
                    comp_missing["denom"] += 1
                    if ac_gr.get("score") == 0:
                        comp_missing["count"] += 1
                # 可追溯率（B.9）
                if faithfulness_claims:
                    traceable_rates.append(_traceable_ratio(faithfulness_claims, retrieved_context))
                # 诊断：召回质量
                if per_doc_labels:
                    total_docs = len(per_doc_labels)
                    irrelevant = sum(1 for d in per_doc_labels if d.get("label") == "不相关")
                    recall_noise_rates.append(irrelevant / total_docs)
                    # Precision@K：K 固定，召回<K 缺位视为不相关（B.5 澄清）
                    top_k = per_doc_labels[:PRECISION_K]
                    relevant_top_k = sum(1 for d in top_k if d.get("label") == "相关")
                    precision_at_k_vals.append(relevant_top_k / PRECISION_K)
                    # MRR
                    first_relevant = None
                    for d in per_doc_labels:
                        if d.get("label") == "相关":
                            try:
                                first_relevant = int(d.get("rank"))
                                break
                            except (TypeError, ValueError):
                                continue
                    reciprocal_ranks.append(0.0 if not first_relevant else 1.0 / first_relevant)
                # 召回矛盾率
                cc = per_grader.get("context_consistency") or {}
                cc_label = str(cc.get("label") or "").strip()
                if cc_label in consistency_labels:
                    consistency_labels[cc_label] += 1
                    consistency_denom += 1
                # §B.8 suspect_faithful_pass
                fai = per_grader.get("faithfulness") or {}
                if fai.get("score") == 1:
                    suspect_faithful_pass["denom_faithful_pass"] += 1
                    hit = False
                    mean_sim = fai.get("mean_evidence_sim")
                    if isinstance(mean_sim, (int, float)) and mean_sim < SUSPECT_SIM_THRESHOLD:
                        suspect_faithful_pass["low_sim"] += 1
                        hit = True
                    if fai.get("single_doc_evidence"):
                        suspect_faithful_pass["single_doc_evidence"] += 1
                        hit = True
                    if cc_label in ("部分矛盾", "完全矛盾"):
                        suspect_faithful_pass["context_contradiction"] += 1
                        hit = True
                    if hit:
                        suspect_faithful_pass["any"] += 1
                # Meta Eval
                if human_overall is not None and str(human_overall).strip() != "":
                    try:
                        hv = int(human_overall)
                        overall_matches_human = (hv == overall)
                        meta_overall_denom += 1
                        if hv == overall:
                            meta_overall_agree += 1
                        # -1 precision（§6.3）：judge 判 -1 中真为 -1 的比例
                        # 分母 = judge 判 -1 的 case；分子 = 其中 human 也判 -1 的
                        for g in GATE_GRADERS:
                            gr = per_grader.get(g)
                            if isinstance(gr, dict) and gr.get("score") == -1:
                                meta_grader_denom[g] += 1
                                if hv == -1:
                                    meta_grader_agree[g] += 1
                    except (TypeError, ValueError):
                        pass
            else:
                # dropped：label ∈ {invalid, error, grader_failed}
                if label in dropped_by_label:
                    dropped_by_label[label] += 1
                else:
                    dropped_by_label[LABEL_ERROR] += 1

            # result_info 回写
            if result_id is not None:
                result_info[result_id] = _build_result_info_entry(
                    label=label, overall=overall, score=score,
                    query=query_text, answer=answer_text,
                    per_grader_summary=per_grader_summary,
                    aggregate_confidence=aggregate_confidence, confidence=confidence,
                    reason=reason, faithfulness_claims=faithfulness_claims,
                    per_doc_labels=per_doc_labels, grader_models=grader_models,
                    trace_id=trace_id, group_id=group_id,
                    human_correctness=human_correctness, human_overall=human_overall,
                    user=user_name, overall_matches_human=overall_matches_human,
                    eval_mode=eval_mode, category=category,
                )
                if in_denom and overall in BADCASE_OVERALL:
                    badcase_list.append(result_id)

            # 快照流水
            snapshot_rows.append({
                "caseIndex": case_index,
                "resultId": result_id,
                "traceId": trace_id,
                "groupId": group_id,
                "category": category,
                "user": user_name,
                "humanCorrectness": human_correctness,
                "humanOverall": human_overall,
                "overallMatchesHuman": overall_matches_human,
                "query": query_text,
                "answer": answer_text or "",
                # query 意图三字段：数据集自带（评估器透传），报表导出单独成列
                "intent_flag": intent_flag,
                "intent_confidence": intent_confidence,
                "intent_reason": intent_reason,
                "label": label if label else LABEL_UNPARSED,
                "overall": overall,
                "score": score if score is not None else 0.0,
                "aggregate_confidence": aggregate_confidence,
                "confidence": confidence,
                "per_grader": per_grader_summary,
                "faithfulness_claims": faithfulness_claims,
                "per_doc_labels": per_doc_labels,
                "reason": reason[:300] if reason else "",
                "grader_models": grader_models,
                "eval_mode": eval_mode,
                # 详情展开面板要用的原始 grader 明细（保留大字段）
                "per_grader_full": per_grader,
                "context_status": inner.get("context_status") or "",
                "context_source": inner.get("context_source") or "",
                # 归一化召回原文，供「参考原始 chunk」区块渲染 doc_id/title/rank/content 全文
                "retrieved_context": retrieved_context,
            })

        # ---------- 派生指标 ----------
        valid_denom = sum(overall_counts.values())
        dropped_count = sum(dropped_by_label.values())

        pass_rate = _safe_percent(overall_counts[OVERALL_PASS], valid_denom)

        # 各维度 -1 率
        minus_one_rates = {}
        for g in MINUS_ONE_GRADERS:
            minus_one_rates[g] = {
                "rate": _safe_percent(minus_one_counts[g], grader_denom[g]),
                "count": minus_one_counts[g],
                "denom": grader_denom[g],
            }
        # v2：必答点缺失率
        comp_missing_rate = _safe_percent(comp_missing["count"], comp_missing["denom"])

        # 诊断
        traceable_rate = round(_safe_mean(traceable_rates) * 100, 2) if traceable_rates else 0.0
        recall_noise_rate = round(_safe_mean(recall_noise_rates) * 100, 2) if recall_noise_rates else 0.0
        precision_at_k = round(_safe_mean(precision_at_k_vals) * 100, 2) if precision_at_k_vals else 0.0
        mrr = _safe_mean(reciprocal_ranks) if reciprocal_ranks else 0.0
        contradiction_count = consistency_labels["部分矛盾"] + consistency_labels["完全矛盾"]
        contradiction_rate = _safe_percent(contradiction_count, consistency_denom)

        # Meta Eval
        meta_eval = None
        if meta_overall_denom > 0:
            meta_eval = {
                "overall_agreement": _safe_percent(meta_overall_agree, meta_overall_denom),
                "overall_denom": meta_overall_denom,
                "overall_agree": meta_overall_agree,
                "per_grader_minus_one_precision": {},
            }
            for g in GATE_GRADERS:
                if meta_grader_denom[g] > 0:
                    meta_eval["per_grader_minus_one_precision"][g] = {
                        "rate": _safe_percent(meta_grader_agree[g], meta_grader_denom[g]),
                        "correct": meta_grader_agree[g],
                        "denom": meta_grader_denom[g],
                    }

        # ============================ 组装报告 ============================
        report = self._build_report(
            total_count=total_count, valid_denom=valid_denom,
            dropped_count=dropped_count, parse_missing=parse_missing,
            overall_counts=overall_counts, dropped_by_label=dropped_by_label,
            pass_rate=pass_rate,
            minus_one_rates=minus_one_rates,
            comp_missing_rate=comp_missing_rate,
            comp_missing=comp_missing,
            conf_counts=conf_counts,
            traceable_rate=traceable_rate,
            traceable_denom=len(traceable_rates),
            recall_noise_rate=recall_noise_rate,
            recall_denom=len(recall_noise_rates),
            precision_at_k=precision_at_k,
            mrr=mrr,
            contradiction_rate=contradiction_rate,
            contradiction_denom=consistency_denom,
            consistency_labels=consistency_labels,
            suspect_faithful_pass=suspect_faithful_pass,
            meta_eval=meta_eval,
            snapshot_rows=snapshot_rows,
        )

        indicator_results_list = self._build_indicator_list(
            total_count=total_count, valid_denom=valid_denom, dropped_count=dropped_count,
            pass_rate=pass_rate,
            minus_one_rates=minus_one_rates,
            comp_missing_rate=comp_missing_rate, comp_missing_denom=comp_missing["denom"],
            traceable_rate=traceable_rate, recall_noise_rate=recall_noise_rate,
            precision_at_k=precision_at_k, mrr=mrr,
            contradiction_rate=contradiction_rate,
            suspect_faithful_pass=suspect_faithful_pass,
            meta_eval=meta_eval,
        )

        # ============================ 生成 HTML 报告 + OSS 上传 ============================
        report_url = _generate_and_upload_report(report, snapshot_rows) or ""
        if report_url:
            for _rid, _info in result_info.items():
                if isinstance(_info, dict):
                    _info["skill_report_url"] = report_url

        return {
            "indicator_results_list": indicator_results_list,
            "result_info": result_info,
            "badcase_list": badcase_list,
            "report": report,
            "eval_result": {
                "eval_report_url": report_url,
            },
        }

    @staticmethod
    def _summarize_per_grader(per_grader):
        """把 kb-grader 的 per_grader 明细压缩成摘要（供 result_info / 快照展示层用）。"""
        if not isinstance(per_grader, dict):
            return {}
        out = {}
        for g, gr in per_grader.items():
            if not isinstance(gr, dict):
                continue
            summary = {
                "score": gr.get("score"),
                "label": gr.get("label"),
                "confidence": gr.get("confidence"),
                "reasoning": (gr.get("reasoning") or "")[:400],
            }
            # 关键指标数字回填
            for k in ("supported_rate", "unsupported_rate", "partial_rate",
                      "mean_evidence_sim", "single_doc_evidence",
                      "coverage_rate", "valid_rate", "raw_score", "per_dim"):
                if k in gr:
                    summary[k] = gr[k]
            out[g] = summary
        return out

    @staticmethod
    def _snapshot_row_unparsed(case_index, result_id, trace_id, group_id, user_name,
                               human_correctness, human_overall, query_text, answer_text,
                               category="", intent_flag="", intent_confidence="",
                               intent_reason=""):
        return {
            "caseIndex": case_index,
            "resultId": result_id,
            "traceId": trace_id,
            "groupId": group_id,
            "category": category,
            "user": user_name,
            "humanCorrectness": human_correctness,
            "humanOverall": human_overall,
            "overallMatchesHuman": None,
            "query": query_text,
            "answer": answer_text or "",
            "intent_flag": intent_flag,
            "intent_confidence": intent_confidence,
            "intent_reason": intent_reason,
            "label": LABEL_UNPARSED,
            "overall": None,
            "score": 0.0,
            "aggregate_confidence": "",
            "confidence": 0.0,
            "per_grader": {},
            "faithfulness_claims": [],
            "per_doc_labels": [],
            "reason": "评估器结果解析失败（evaluatorResult 缺失或格式异常）",
            "grader_models": {},
            "eval_mode": "",
            "per_grader_full": {},
            "retrieved_context": [],
        }

    # ---------- 组装完整报告 ----------

    def _build_report(
        self, total_count, valid_denom, dropped_count, parse_missing,
        overall_counts, dropped_by_label, pass_rate,
        minus_one_rates, comp_missing_rate, comp_missing,
        conf_counts,
        traceable_rate, traceable_denom,
        recall_noise_rate, recall_denom,
        precision_at_k, mrr,
        contradiction_rate, contradiction_denom, consistency_labels,
        suspect_faithful_pass, meta_eval, snapshot_rows,
    ):
        faith_minus = minus_one_rates.get("faithfulness", {}).get("rate", 0.0)
        # 仅统计评估器明确记录的状态。旧数据缺字段时不能推断为“无召回”。
        context_status_counts = {"ok": 0, "empty": 0, "unrecognized": 0}
        for row in snapshot_rows:
            status = row.get("context_status")
            if status in context_status_counts:
                context_status_counts[status] += 1
        context_note = ""
        if any(context_status_counts.values()):
            context_note = (f"召回解析正常 {context_status_counts['ok']} 条，"
                            f"无召回 {context_status_counts['empty']} 条。")
            if context_status_counts["unrecognized"]:
                context_note += (f"另有 {context_status_counts['unrecognized']} 条召回格式未识别，"
                                 "已跳过忠实度，请复核输入格式。")
        return {
            "context_status_counts": context_status_counts,
            "note": (
                f"优质率 {pass_rate}%（有效样本 {valid_denom}，无效 {dropped_count}）· "
                f"忠实度 -1 {faith_minus}% · 必答点缺失 {comp_missing_rate}% · "
                f"召回噪声 {recall_noise_rate}% · 可追溯 {traceable_rate}% · "
                f"{_faithfulness_report_note(snapshot_rows)}"
                f"{context_note}"
                "必答组未满足时完整性得0。链接未验证时默认有效。业务规则正确性需人工抽检。"
            ),
            "kpi_cards": [
                {
                    "label": "优质率 pass_rate",
                    "value": pass_rate, "unit": "%",
                    "accent": self._acc_accent(pass_rate),
                    "footer": f"{overall_counts[OVERALL_PASS]}/{valid_denom} 有效样本",
                    "sub": "北极星 · 可自动评维度",
                },
                {
                    "label": "忠实度 -1 率",
                    "value": faith_minus, "unit": "%",
                    "accent": self._minus_accent(faith_minus),
                    "footer": (
                        f"{minus_one_rates['faithfulness']['count']}/"
                        f"{minus_one_rates['faithfulness']['denom']} 忠实度得 -1"
                    ),
                    "sub": "Gate 一票否决",
                },
                {
                    "label": "必答点缺失率",
                    "value": comp_missing_rate, "unit": "%",
                    "accent": self._minus_accent(comp_missing_rate),
                    "footer": (
                        f"{comp_missing.get('count', 0)}/"
                        f"{comp_missing.get('denom', 0)} 必答组未满足"
                    ),
                    "sub": "v2 · 必答1(1.1-2.3 六选一) · 必答2(3.1/3.2 二选一)",
                },
                {
                    "label": "召回噪声率",
                    "value": recall_noise_rate, "unit": "%",
                    "accent": self._minus_accent(recall_noise_rate),
                    "footer": f"{recall_denom} case 有召回；仅诊断",
                    "sub": f"P@{PRECISION_K} {precision_at_k}%",
                },
                {
                    "label": "可追溯率 traceable",
                    "value": traceable_rate, "unit": "%",
                    "accent": self._acc_accent(traceable_rate),
                    "footer": f"{traceable_denom} 条样本有可核对的断言",
                    "sub": "断言可追溯至召回文档的比例",
                },
            ],
            "distribution": {
                "total": total_count,
                "segments": [
                    {"label": "通过 pass", "key": "pass",
                     "count": overall_counts[OVERALL_PASS], "color": "#16a34a"},
                    {"label": "可接受待优化", "key": "acceptable",
                     "count": overall_counts[OVERALL_ACCEPTABLE], "color": "#e0920a"},
                    {"label": "不可接受 reject", "key": "reject",
                     "count": overall_counts[OVERALL_REJECT], "color": "#dc2626"},
                    {"label": "判定失败", "key": "grader_failed",
                     "count": dropped_by_label.get(LABEL_GRADER_FAILED, 0), "color": "#94a3b8"},
                    {"label": "无效", "key": "invalid",
                     "count": dropped_by_label.get(LABEL_INVALID, 0), "color": "#c9cdd4"},
                    {"label": "评测异常", "key": "error",
                     "count": dropped_by_label.get(LABEL_ERROR, 0) + dropped_by_label.get(LABEL_UNPARSED, 0),
                     "color": "#5b6673"},
                ],
            },
            "minus_one_rates": minus_one_rates,
            "recall_quality": {
                "precision_at_k": precision_at_k,
                "k": PRECISION_K,
                "mrr": round(mrr, 4),
                "recall_noise_rate": recall_noise_rate,
                "recall_denom": recall_denom,
                "contradiction_rate": contradiction_rate,
                "contradiction_denom": contradiction_denom,
                "consistency_labels": consistency_labels,
            },
            "suspect_faithful_pass": suspect_faithful_pass,
            "signal_quality": {
                "high_count": conf_counts["high"],
                "mid_count": conf_counts["mid"],
                "low_count": conf_counts["low"],
                "high_rate": _safe_percent(conf_counts["high"], sum(conf_counts.values())),
                "mid_rate": _safe_percent(conf_counts["mid"], sum(conf_counts.values())),
                "low_rate": _safe_percent(conf_counts["low"], sum(conf_counts.values())),
            },
            "meta_eval": meta_eval,
            "snapshot": {
                "count": len(snapshot_rows),
                "rows": snapshot_rows,
            },
        }

    @staticmethod
    def _acc_accent(v):
        if v >= 85.0:
            return "ok"
        if v >= 70.0:
            return "warn"
        return "err"

    @staticmethod
    def _minus_accent(v):
        """-1 率越低越好。"""
        if v <= 10.0:
            return "ok"
        if v <= 25.0:
            return "warn"
        return "err"

    # ---------- 平台标准 indicator 扁平列表 ----------

    @staticmethod
    def _build_indicator_list(
        total_count, valid_denom, dropped_count,
        pass_rate,
        minus_one_rates, comp_missing_rate, comp_missing_denom,
        traceable_rate, recall_noise_rate,
        precision_at_k, mrr, contradiction_rate,
        suspect_faithful_pass, meta_eval,
    ):
        items = [
            {"name": "优质率 pass_rate", "title": "结果指标",
             "value": pass_rate, "unit": "%",
             "description": f"有效样本 {valid_denom}（无效 {dropped_count}）"},
        ]
        for g in MINUS_ONE_GRADERS:
            m = minus_one_rates.get(g, {})
            items.append({
                "name": f"{_GRADER_ZH.get(g, g)} -1 率",
                "title": "诊断 · 各维度 -1 率",
                "value": m.get("rate", 0.0), "unit": "%",
                "description": f"{m.get('count', 0)}/{m.get('denom', 0)}",
            })
        items.append({
            "name": "必答点缺失率", "title": "结果指标 · v2",
            "value": comp_missing_rate, "unit": "%",
            "description": f"{comp_missing_rate}% ({comp_missing_denom} case 参与 completeness 判定)",
        })
        items.extend([
            {"name": f"Precision@{PRECISION_K}", "title": "诊断 · 检索质量",
             "value": precision_at_k, "unit": "%",
             "description": f"top-{PRECISION_K} 中相关文档占比"},
            {"name": "MRR", "title": "诊断 · 检索质量",
             "value": round(mrr, 4), "unit": "",
             "description": "首个相关篇的倒数排名（越高越好）"},
            {"name": "召回噪声率", "title": "诊断 · 检索质量",
             "value": recall_noise_rate, "unit": "%",
             "description": "不相关文档在召回集里的占比"},
            {"name": "召回矛盾率", "title": "诊断 · 内容质量",
             "value": contradiction_rate, "unit": "%",
             "description": "召回集内多篇打架的 case 占比"},
            {"name": "可追溯率 traceable", "title": "诊断 · 可追溯",
             "value": traceable_rate, "unit": "%",
             "description": "claim 挂到具体 evidence_doc 的占比"},
            {"name": "可疑忠实通过", "title": "诊断 · 盲区",
             "value": suspect_faithful_pass.get("any", 0), "unit": "条",
             "description": (
                 f"faithfulness=1 但相似度低/孤证/召回矛盾任一命中；"
                 f"分母 {suspect_faithful_pass.get('denom_faithful_pass', 0)}"
             )},
        ])
        if meta_eval:
            items.append({
                "name": "Meta Eval · overall 一致率", "title": "judge 健康度",
                "value": meta_eval["overall_agreement"], "unit": "%",
                "description": (
                    f"{meta_eval['overall_agree']}/{meta_eval['overall_denom']}；"
                    "对齐 §6.3 校准阈值"
                ),
            })
            for g, m in meta_eval.get("per_grader_minus_one_precision", {}).items():
                items.append({
                    "name": f"{_GRADER_ZH.get(g, g)} -1 precision",
                    "title": "judge 健康度",
                    "value": m["rate"], "unit": "%",
                    "description": f"{m['correct']}/{m['denom']}（§6.3 门槛 ≥95%）",
                })
        return items


# ============================================================================
# OSS 上传（复用 router 骨架，仅换 key 前缀）
# ============================================================================

def _upload_to_oss(file_path, key, timeout=30, content_type="text/html"):
    if not (OSS_UPLOAD_URL and OSS_BUCKET):
        return None
    if requests is None:
        print("⚠️ requests 未安装，跳过 OSS 上传")
        return None
    try:
        with open(file_path, "rb") as fh:
            files = {"file": (Path(file_path).name, fh, content_type)}
            data = {"bucketName": OSS_BUCKET, "key": key}
            resp = requests.post(OSS_UPLOAD_URL, files=files, data=data, timeout=timeout)
        if resp.status_code != 200:
            print(f"OSS 上传失败 HTTP {resp.status_code}")
            return None
        result = resp.json()
        if not result.get("success"):
            print("OSS 上传服务未确认成功")
            return None
        file_url = result.get("fileUrl") or ""
        return (OSS_VIEW_PREFIX + file_url) if file_url else None
    except Exception as e:  # noqa: BLE001
        print(f"OSS 上传异常（{type(e).__name__}）")
        return None


def _csv_escape(v):
    """对齐 JS 端 csvEscape 逻辑: 含逗号/双引号/换行的值用双引号包裹, 内部双引号变两个。"""
    if v is None:
        return ""
    s = str(v)
    if any(c in s for c in ('"', ',', '\n', '\r')):
        s = '"' + s.replace('"', '""') + '"'
    return s


def _csv_join_row(vals):
    return ",".join(_csv_escape(v) for v in vals)


def _build_export_rows(snapshot_rows):
    """抽出 export_rows 构建, 让 HTML 内嵌 snapshot_json 与 Python 侧 CSV 导出共用同一份数据。"""
    rows = []
    for r in snapshot_rows:
        faith = (r.get("per_grader_full") or {}).get("faithfulness") or {}
        meta = faith.get("meta") or {}
        rows.append({
            "caseIndex": r.get("caseIndex", ""),
            "resultId": r.get("resultId", "") if r.get("resultId") is not None else "",
            "traceId": r.get("traceId", ""),
            "groupId": r.get("groupId", ""),
            "category": r.get("category", ""),
            "user": r.get("user", ""),
            "query": r.get("query", ""),
            # query 意图三字段（数据集自带）：下载导出单独成三列
            "intent_flag": r.get("intent_flag", ""),
            "intent_confidence": r.get("intent_confidence", ""),
            "intent_reason": r.get("intent_reason", ""),
            "answer": r.get("answer", ""),
            "label": r.get("label", ""),
            "overall": r.get("overall") if r.get("overall") is not None else "",
            "aggregate_confidence": r.get("aggregate_confidence", ""),
            "faithfulness_score": (r.get("per_grader") or {}).get("faithfulness", {}).get("score"),
            "intent_match_score": (r.get("per_grader") or {}).get("intent_match", {}).get("score"),
            "answer_completeness_score": (r.get("per_grader") or {}).get("answer_completeness", {}).get("score"),
            "link_validity_score": (r.get("per_grader") or {}).get("link_validity", {}).get("score"),
            "structure_ux_score": (r.get("per_grader") or {}).get("structure_ux", {}).get("score"),
            "humanCorrectness": r.get("humanCorrectness", ""),
            "humanOverall": r.get("humanOverall") if r.get("humanOverall") is not None else "",
            "reason": r.get("reason", ""),
            # 从原始评分记录提取，旧版未提供的字段保留为空。
            "prompt_version": meta.get("prompt_version"),
            "pass_threshold": meta.get("pass_threshold"),
            "score_policy": meta.get("score_policy"),
            "supported_rate": faith.get("supported_rate"),
            "strict_unsupported_count": faith.get("strict_unsupported_count"),
            # 「下载详情」用: 逐 claim 拆行时对齐 faithfulness 逐 claim 明细表全部字段
            # (id / claim 文本 / 分类 / label / evidence_doc / sim / evidence 原文)
            "claims": [
                {
                    "id": cl.get("id") or "",
                    "text": (cl.get("text") or ""),
                    "category": (
                        cl.get("category")
                        or _classify_chunk("", cl.get("text") or "")
                    ),
                    # False 同样是有效原始标记。只有缺失时才允许导出端按分类兜底。
                    "strict": cl.get("strict"),
                    "label": cl.get("label") or "",
                    "evidence_doc_id": cl.get("evidence_doc_id") or "",
                    "evidence_sim": cl.get("evidence_sim"),
                    "evidence_span": cl.get("evidence_span") or "",
                    "evidence_doc_title": cl.get("evidence_doc_title") or "",
                    "evidence_doc_content": cl.get("evidence_doc_content") or "",
                }
                for cl in (faith.get("claims") or [])
                if isinstance(cl, dict)
            ],
        })
    return rows


def _build_csv_snapshot(export_rows):
    """对齐 JS exportCsv: 导出现状快照。"""
    headers = [
        "#", "resultId", "traceId", "groupId", "category", "user", "query",
        "intent_flag", "intent_confidence", "intent_reason",
        "answer", "label", "overall",
        "aggregate_confidence", "faithfulness", "intent_match", "answer_completeness",
        "link_validity", "structure_ux", "human_overall", "human_correctness", "reason",
        "prompt_version", "pass_threshold", "score_policy", "supported_rate", "strict_unsupported_count",
    ]
    keys = [
        "caseIndex", "resultId", "traceId", "groupId", "category", "user", "query",
        "intent_flag", "intent_confidence", "intent_reason",
        "answer", "label", "overall",
        "aggregate_confidence", "faithfulness_score", "intent_match_score", "answer_completeness_score",
        "link_validity_score", "structure_ux_score", "humanOverall", "humanCorrectness", "reason",
        "prompt_version", "pass_threshold", "score_policy", "supported_rate", "strict_unsupported_count",
    ]
    lines = [_csv_join_row(headers)]
    for r in export_rows:
        lines.append(_csv_join_row([r.get(k) for k in keys]))
    return "﻿" + "\r\n".join(lines)


def _fmt_sim(v):
    if v is None or v == "":
        return ""
    try:
        return f"{float(v):.3f}"
    except (TypeError, ValueError):
        return ""


def _build_csv_detail(export_rows):
    """对齐 JS exportDetailCsv: 按 claim 逐行拆详情。"""
    headers = [
        "resultId", "traceId", "groupId", "user", "query",
        "intent_flag", "intent_confidence", "intent_reason",
        "query意图分类", "answer",
        "claim_id", "claim文本", "分类", "严格性", "label", "evidence_doc", "sim",
        "LLM抓取的支持片段", "命中chunk标题", "命中chunk全文",
        "prompt_version", "pass_threshold", "score_policy", "supported_rate", "strict_unsupported_count",
        "overall", "faithfulness", "human_overall",
    ]
    lines = [_csv_join_row(headers)]
    for r in export_rows:
        claims = r.get("claims") or []
        audit_fields = [
            r.get("prompt_version"), r.get("pass_threshold"), r.get("score_policy"),
            r.get("supported_rate"), r.get("strict_unsupported_count"),
            r.get("overall"), r.get("faithfulness_score"), r.get("humanOverall"),
        ]
        if not claims:
            lines.append(_csv_join_row([
                r.get("resultId"), r.get("traceId"), r.get("groupId"), r.get("user"), r.get("query"),
                r.get("intent_flag"), r.get("intent_confidence"), r.get("intent_reason"),
                r.get("category"), r.get("answer"),
                "", "", "", "", "", "", "", "", "", "",
                *audit_fields,
            ]))
            continue
        for cl in claims:
            strict_val = cl.get("strict")
            if strict_val is None:
                strict_val = (cl.get("category") or "") in ("规则", "系统操作")
            lines.append(_csv_join_row([
                r.get("resultId"), r.get("traceId"), r.get("groupId"), r.get("user"), r.get("query"),
                r.get("intent_flag"), r.get("intent_confidence"), r.get("intent_reason"),
                r.get("category"), r.get("answer"),
                cl.get("id"), cl.get("text"), cl.get("category"),
                "严格" if strict_val else "宽松", cl.get("label"),
                cl.get("evidence_doc_id"), _fmt_sim(cl.get("evidence_sim")),
                cl.get("evidence_span"), cl.get("evidence_doc_title"), cl.get("evidence_doc_content"),
                *audit_fields,
            ]))
    return "﻿" + "\r\n".join(lines)


def _build_csv_meta_disagreement(export_rows):
    """对齐 JS exportMetaDisagreement: judge overall 与 human_overall 不一致的 case。"""
    headers = [
        "#", "resultId", "traceId", "category", "user", "query",
        "intent_flag", "intent_confidence", "intent_reason",
        "answer", "label", "overall", "human_overall",
        "faithfulness", "intent_match", "answer_completeness", "link_validity", "structure_ux",
        "aggregate_confidence", "human_correctness", "reason",
        "prompt_version", "pass_threshold", "score_policy", "supported_rate", "strict_unsupported_count",
    ]
    keys = [
        "caseIndex", "resultId", "traceId", "category", "user", "query",
        "intent_flag", "intent_confidence", "intent_reason",
        "answer", "label", "overall", "humanOverall",
        "faithfulness_score", "intent_match_score", "answer_completeness_score",
        "link_validity_score", "structure_ux_score",
        "aggregate_confidence", "humanCorrectness", "reason",
        "prompt_version", "pass_threshold", "score_policy", "supported_rate", "strict_unsupported_count",
    ]
    lines = [_csv_join_row(headers)]
    for r in export_rows:
        ho = _overall_value(r.get("humanOverall"))
        auto = _overall_value(r.get("overall"))
        if ho is None or auto is None or ho == auto:
            continue
        lines.append(_csv_join_row([r.get(k) for k in keys]))
    return "﻿" + "\r\n".join(lines)


def _generate_and_upload_report(report_dict, snapshot_rows):
    if not (OSS_UPLOAD_URL and OSS_BUCKET):
        return ""
    # 配置存储服务后才生成并上传 HTML 和三份 CSV。
    # V8 字符串 / Blob / createObjectURL 上限而失败。改成 Python 侧同步产出 3 个 CSV,
    # 与 HTML 一起传 OSS, 前端下载按钮优先走 OSS 链接。
    export_rows = _build_export_rows(snapshot_rows)
    csv_payloads = [
        ("snapshot", _build_csv_snapshot(export_rows)),
        ("detail", _build_csv_detail(export_rows)),
        ("meta_disagreement", _build_csv_meta_disagreement(export_rows)),
    ]
    ts = int(time.time() * 1000)
    base_key = f"{OSS_KEY_PREFIX}/kb-report-{ts}"
    csv_urls = {}
    csv_tmp_paths = []
    try:
        for kind, payload in csv_payloads:
            fd, tmp_name = tempfile.mkstemp(prefix=f"kb-{kind}-", suffix=".csv")
            import os as _os
            _os.close(fd)
            tmp_p = Path(tmp_name)
            tmp_p.write_text(payload, encoding="utf-8")
            csv_tmp_paths.append(tmp_p)
            url = _upload_to_oss(
                str(tmp_p), f"{base_key}-{kind}.csv",
                content_type="text/csv",
            )
            if url:
                csv_urls[kind] = url
    except Exception as e:  # noqa: BLE001
        print(f"[IndicatorCalculator] CSV 生成或上传异常（{type(e).__name__}）")
    finally:
        for p in csv_tmp_paths:
            try:
                if p.exists():
                    p.unlink()
            except OSError:
                pass

    html_content = _render_report_html(report_dict, snapshot_rows, csv_urls=csv_urls,
                                       export_rows=export_rows)
    tmp_path = None
    try:
        fd, tmp_name = tempfile.mkstemp(prefix="kb-report-", suffix=".html")
        import os as _os
        _os.close(fd)
        tmp_path = Path(tmp_name)
        tmp_path.write_text(html_content, encoding="utf-8")
        url = _upload_to_oss(str(tmp_path), f"{base_key}.html")
        if url:
            print("[IndicatorCalculator] 报告上传成功")
        else:
            print("[IndicatorCalculator] ⚠️ OSS 报告上传失败，report_url 留空")
        return url
    except Exception as e:  # noqa: BLE001
        print(f"[IndicatorCalculator] 报告生成或上传异常（{type(e).__name__}）")
        return None
    finally:
        if tmp_path is not None and tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass


# ============================================================================
# HTML 报告渲染（下一节 Edit 追加）
# ============================================================================

def _esc(s):
    if s is None:
        return ""
    return _html.escape(str(s), quote=True)


def _fmt_num(n):
    try:
        return f"{int(n):,}"
    except (TypeError, ValueError):
        return str(n)


def _render_report_html(report, snapshot_rows, csv_urls=None, export_rows=None):
    """占位。真实渲染函数在文件末尾追加节里定义。"""
    return _render_report_html_impl(report, snapshot_rows, csv_urls=csv_urls,
                                    export_rows=export_rows)


# 具体渲染实现（KPI/donut/-1 率横条/召回质量/Meta Eval/快照/CSS/JS）

def _render_report_html_impl(report, snapshot_rows, csv_urls=None, export_rows=None):
    kpi_cards = report.get("kpi_cards") or []
    dist = report.get("distribution") or {"total": 0, "segments": []}
    minus_one_rates = report.get("minus_one_rates") or {}
    recall_quality = report.get("recall_quality") or {}
    suspect = report.get("suspect_faithful_pass") or {}
    meta_eval = report.get("meta_eval")
    note = report.get("note") or ""

    css = _report_css()
    kpi_html = _render_kpi(kpi_cards)
    donut_html = _render_donut(dist)
    minus_one_html = _render_minus_one_rates(minus_one_rates)
    recall_html = _render_recall_summary(recall_quality, suspect)
    meta_html = _render_kb_meta_eval(meta_eval, snapshot_rows)
    table_html = _render_snapshot_table(snapshot_rows)

    # CSV 导出用的轻量行 (与 Python 侧 OSS CSV 共用同一份构建逻辑；
    # 调用方已构建时直接复用，避免对全量 case 再跑一遍 claim 分类)
    if export_rows is None:
        export_rows = _build_export_rows(snapshot_rows)
    snapshot_json = json.dumps(export_rows, ensure_ascii=False).replace("</", "<\\/")
    # 服务端预生成 CSV 的 OSS 链接: 前端下载优先走 OSS, 缺省回退到浏览器拼装
    csv_urls_json = json.dumps(csv_urls or {}, ensure_ascii=False)
    stamp = time.strftime("%Y-%m-%d %H:%M:%S")

    return f"""<!DOCTYPE html>
<html lang="zh-CN">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>知识库问答评测报告</title>
<style>{css}</style>
</head>
<body>
<div class="app">
  <header class="topbar">
    <div class="brand-logo">
      <span class="mark">
        <svg viewBox="0 0 24 24" fill="none"><path d="M12 2l8 4.5v9L12 20l-8-4.5v-9L12 2z" fill="#fff" opacity=".95"/><path d="M12 6.5l4 2.2v4.6L12 15.5l-4-2.2V8.7l4-2.2z" fill="#d9382c"/></svg>
      </span>
      <span class="name">KB <b>Eval</b></span>
    </div>
    <div class="topnav">
      <span class="crumb">评测中心 · 知识库问答质量</span>
    </div>
    <div class="spacer"></div>
    <div class="updated-note"><span class="dot"></span>生成时间 {stamp}</div>
  </header>

  <main class="main">
    <div class="page-head">
      <h1>知识库问答评测报告</h1>
      <span class="sub">全量样本 {dist.get('total', 0)} 条 · 7 grader Gate/Score/诊断合成 · 一份报告涵盖聚合指标 & 单 case 明细</span>
    </div>

    <div class="report-note">{_esc(note)}</div>

    <section class="kpi-row">{kpi_html}</section>

    <section class="grid-2">
      <div class="panel">
        <div class="panel-head">
          <div><h3>三值分布</h3><div class="p-sub">overall ∈ 1/0/-1 分布 + dropped 桶</div></div>
        </div>
        <div class="panel-body">{donut_html}</div>
      </div>
      <div class="panel">
        <div class="panel-head">
          <div><h3>各维度 -1 率</h3><div class="p-sub">4 Gate + 1 Score · 分维度诊断哪个拖分</div></div>
        </div>
        <div class="panel-body">{minus_one_html}</div>
      </div>
    </section>

    <section class="grid-2">
      <div class="panel">
        <div class="panel-head">
          <div><h3>召回质量摘要</h3><div class="p-sub">Precision@{PRECISION_K} · MRR · 噪声率 · 矛盾率 · §B.8 可疑忠实通过</div></div>
        </div>
        <div class="panel-body">{recall_html}</div>
      </div>
      <div class="panel">
        <div class="panel-head">
          <div><h3>Meta Eval · judge 健康度</h3><div class="p-sub">judge vs 人工 human_overall；§6.3 校准门槛</div></div>
        </div>
        <div class="panel-body">{meta_html}</div>
      </div>
    </section>

    <section class="table-panel">
      <div class="tp-head">
        <h3>快照流水 · 每条 case 独立展开 <span class="count-pill">{len(snapshot_rows)} 条</span></h3>
        <div class="tp-tools">
          <div class="label-filter" id="labelFilter">
            <button type="button" class="lf-toggle" id="lfToggle">
              <span id="lfSummary">全部结果</span>
              <svg width="12" height="12" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5"><path d="M6 9l6 6 6-6"/></svg>
            </button>
            <div class="lf-menu" id="lfMenu" hidden>
              <div class="lf-actions">
                <button type="button" class="lf-act" data-lf-act="all">全选</button>
                <button type="button" class="lf-act" data-lf-act="none">清空</button>
              </div>
              <label class="lf-item"><input type="checkbox" value="pass" checked><span class="label-pill ok">通过</span></label>
              <label class="lf-item"><input type="checkbox" value="acceptable" checked><span class="label-pill warn">可接受</span></label>
              <label class="lf-item"><input type="checkbox" value="reject" checked><span class="label-pill err">不可接受</span></label>
              <label class="lf-item"><input type="checkbox" value="grader_failed" checked><span class="label-pill void">判定失败</span></label>
              <label class="lf-item"><input type="checkbox" value="invalid" checked><span class="label-pill void">数据无效</span></label>
              <label class="lf-item"><input type="checkbox" value="error" checked><span class="label-pill void">评测异常</span></label>
              <label class="lf-item"><input type="checkbox" value="unparsed" checked><span class="label-pill void">未解析</span></label>
            </div>
          </div>
          <input type="text" id="searchInp" class="search-inp" placeholder="搜索 query / resultId / user / reason …">
          <button type="button" id="exportBtn" class="export-btn" title="导出当前筛选结果为 CSV">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
            导出 CSV
          </button>
          <button type="button" id="exportDetailBtn" class="export-btn" title="按 claim 逐行导出详情(含 claim 文本 & 分类)">
            <svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"><path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>
            下载详情
          </button>
        </div>
      </div>
      <div class="tbl-wrap">{table_html}</div>
    </section>
  </main>
</div>
<script>window.__snapshotData = {snapshot_json};</script>
<script>window.__csvUrls = {csv_urls_json};</script>
<script>{_report_js()}</script>
</body>
</html>"""


def _render_kpi(cards):
    def _accent_cls(a):
        return {"ok": "accent-ok", "err": "accent-err", "warn": "accent-warn",
                "total": "accent-total"}.get(a, "")
    parts = []
    for c in cards:
        cls = _accent_cls(c.get("accent"))
        sub = c.get("sub") or ""
        sub_html = f'<span class="k-sub">{_esc(sub)}</span>' if sub else ""
        label_text = c.get("label") or ""
        help_html = _metric_help_html(label_text)
        parts.append(
            f'<div class="kpi {cls}">'
            f'<div class="k-top"><span class="k-label">{_esc(label_text)}{help_html}</span>'
            f'{sub_html}</div>'
            f'<div class="k-val">{_esc(c.get("value"))}<span class="unit">{_esc(c.get("unit", ""))}</span></div>'
            f'<div class="k-foot">{_esc(c.get("footer", ""))}</div>'
            f'</div>'
        )
    return "".join(parts) if parts else '<div class="kpi"><div class="k-label">无数据</div></div>'


def _render_donut(dist):
    segments = dist.get("segments") or []
    total = sum(int(s.get("count") or 0) for s in segments) or 1
    cx, cy, r_outer, r_inner = 110, 110, 90, 60
    r_mid = (r_outer + r_inner) / 2
    stroke_w = r_outer - r_inner
    circumference = 2 * 3.14159265 * r_mid
    offset = 0.0
    svg_segs, legend_rows = [], []
    for s in segments:
        count = int(s.get("count") or 0)
        if count <= 0:
            legend_rows.append(
                f'<div class="lg-item"><span class="sw" style="background:{_esc(s.get("color","#ccc"))}"></span>'
                f'<span class="lg-name">{_esc(s.get("label"))}</span>'
                f'<span class="lg-count">0</span><span class="lg-pct">0.0%</span></div>'
            )
            continue
        frac = count / total
        seg_len = circumference * frac
        gap = max(0.0, circumference - seg_len)
        svg_segs.append(
            f'<circle cx="{cx}" cy="{cy}" r="{r_mid}" fill="none" '
            f'stroke="{_esc(s.get("color","#ccc"))}" stroke-width="{stroke_w}" '
            f'stroke-dasharray="{seg_len:.3f} {gap:.3f}" '
            f'stroke-dashoffset="{-offset:.3f}" '
            f'transform="rotate(-90 {cx} {cy})" />'
        )
        offset += seg_len
        legend_rows.append(
            f'<div class="lg-item"><span class="sw" style="background:{_esc(s.get("color","#ccc"))}"></span>'
            f'<span class="lg-name">{_esc(s.get("label"))}</span>'
            f'<span class="lg-count">{_fmt_num(count)}</span>'
            f'<span class="lg-pct">{frac*100:.1f}%</span></div>'
        )
    svg = (
        f'<svg class="donut-svg" viewBox="0 0 220 220">'
        f'{"".join(svg_segs)}'
        f'<text x="{cx}" y="{cy-4}" text-anchor="middle" font-size="26" font-weight="800" fill="#1d2129">{_fmt_num(dist.get("total",0))}</text>'
        f'<text x="{cx}" y="{cy+18}" text-anchor="middle" font-size="12" fill="#86909c">评测样本</text>'
        f'</svg>'
    )
    legend = f'<div class="donut-legend">{"".join(legend_rows)}</div>'
    return f'<div class="donut-wrap">{svg}{legend}</div>'


def _render_minus_one_rates(minus_one_rates):
    """5 维 -1 率横条图：Gate 4 项 + Score 1 项。数值越低越好。"""
    order = MINUS_ONE_GRADERS
    rows_html = []
    max_rate = max((minus_one_rates.get(g, {}).get("rate", 0.0) for g in order), default=0.0)
    scale = max(max_rate, 30.0)  # 至少留 30% 视觉空间，小数值不会被拉太长
    for g in order:
        m = minus_one_rates.get(g) or {}
        rate = float(m.get("rate") or 0.0)
        cnt = m.get("count", 0)
        denom = m.get("denom", 0)
        gtype = _GRADER_TYPE_ZH.get(g, "")
        color = "var(--err)" if rate > 25 else ("var(--warn)" if rate > 10 else "var(--ok)")
        width = min(100.0, rate / scale * 100.0) if scale > 0 else 0
        # tooltip 命中 "{中文名} -1 率" 完整 key, 与 _METRIC_DEFS 对齐
        gname_zh = _GRADER_ZH.get(g, g)
        help_html = _help_icon(f"{gname_zh} -1 率")
        rows_html.append(
            f'<div class="signal-row">'
            f'<span class="lab" style="width:150px">{_esc(gname_zh)}{help_html} '
            f'<span class="type-pill">{_esc(gtype)}</span></span>'
            f'<span class="bar"><span style="width:{width:.1f}%;background:{color}"></span></span>'
            f'<span class="val" style="width:130px">{rate:.2f}% · {cnt}/{denom}</span>'
            f'</div>'
        )
    return f'<div class="signal-list">{"".join(rows_html)}</div>'


def _render_recall_summary(recall_quality, suspect):
    """召回质量 4 数字卡 + §B.8 可疑忠实通过明细。"""
    p_at_k = recall_quality.get("precision_at_k", 0.0)
    k = recall_quality.get("k", PRECISION_K)
    mrr = recall_quality.get("mrr", 0.0)
    noise = recall_quality.get("recall_noise_rate", 0.0)
    denom = recall_quality.get("recall_denom", 0)
    contra = recall_quality.get("contradiction_rate", 0.0)
    contra_denom = recall_quality.get("contradiction_denom", 0)
    con_labels = recall_quality.get("consistency_labels", {})
    stats_html = (
        f'<div class="stat-grid">'
        f'<div class="stat"><div class="stat-v">{p_at_k:.2f}<span class="stat-u">%</span></div>'
        f'<div class="stat-l">Precision@{k}{_help_icon(f"Precision@{k}")}</div>'
        f'<div class="stat-d">top-{k} 中相关文档占比 · 分母 {denom}</div></div>'
        f'<div class="stat"><div class="stat-v">{mrr:.3f}</div>'
        f'<div class="stat-l">MRR{_help_icon("MRR")}</div>'
        f'<div class="stat-d">首个相关篇的倒数排名（越高越好）</div></div>'
        f'<div class="stat"><div class="stat-v">{noise:.2f}<span class="stat-u">%</span></div>'
        f'<div class="stat-l">召回噪声率{_help_icon("召回噪声率")}</div>'
        f'<div class="stat-d">不相关文档占比 · mean 覆盖 {denom} case</div></div>'
        f'<div class="stat"><div class="stat-v">{contra:.2f}<span class="stat-u">%</span></div>'
        f'<div class="stat-l">召回矛盾率{_help_icon("召回矛盾率")}</div>'
        f'<div class="stat-d">分母 {contra_denom} · 一致/部分/完全 = '
        f'{con_labels.get("一致", 0)}/{con_labels.get("部分矛盾", 0)}/{con_labels.get("完全矛盾", 0)}</div></div>'
        f'</div>'
    )
    # §B.8 可疑忠实通过
    denom_pass = suspect.get("denom_faithful_pass", 0)
    any_hit = suspect.get("any", 0)
    low_sim = suspect.get("low_sim", 0)
    single = suspect.get("single_doc_evidence", 0)
    contradict = suspect.get("context_contradiction", 0)
    if denom_pass > 0:
        pct = round(any_hit * 100.0 / denom_pass, 2)
        suspect_html = (
            f'<div class="suspect-block">'
            f'<div class="suspect-title">§B.8 可疑忠实通过 · 只报不判{_help_icon("可疑忠实通过")}</div>'
            f'<div class="suspect-body">'
            f'faithfulness=1 共 <b>{denom_pass}</b> 条，其中命中至少一条盲区信号 <b>{any_hit}</b> 条 '
            f'（<span class="suspect-pct">{pct}%</span>）。'
            f'<span class="suspect-detail">相似度低 {low_sim} · 孤证 {single} · 召回矛盾 {contradict}</span>'
            f'</div></div>'
        )
    else:
        suspect_html = (
            f'<div class="suspect-block"><div class="suspect-title">§B.8 可疑忠实通过{_help_icon("可疑忠实通过")}</div>'
            '<div class="suspect-body">无 faithfulness=1 的 case，跳过</div></div>'
        )
    return stats_html + suspect_html


def _render_kb_meta_eval(meta_eval, snapshot_rows):
    if not meta_eval:
        return (
            '<div class="meta-rows">'
            '<div class="meta-row"><span class="k">状态</span>'
            '<span class="v">数据集无 human_overall 标注，Meta Eval 未接入</span></div>'
            '<div class="meta-hint">按 §6.3，overall -1 precision ≥ 95% 才可让 Gate 自动定案；'
            '需要在数据集中补 human_overall 字段（-1/0/1）后重跑</div>'
            '</div>'
        )
    overall_rate = meta_eval.get("overall_agreement", 0.0)
    overall_agree = meta_eval.get("overall_agree", 0)
    overall_denom = meta_eval.get("overall_denom", 0)
    rows = [
        ('<span class="k">Overall 一致率</span>',
         f'<span class="v"><b>{overall_rate}%</b> ({overall_agree}/{overall_denom})</span>'),
    ]
    precision_map = meta_eval.get("per_grader_minus_one_precision", {}) or {}
    # 只列 judge 判过 -1 的 grader；否则 precision 没有分母，避免"0% 未达标"误读
    for g in GATE_GRADERS:
        m = precision_map.get(g)
        if not m or m.get("denom", 0) == 0:
            continue
        rate = m["rate"]
        status = "✓ 达标" if rate >= 95 else ("⚠ 边缘" if rate >= 85 else "✗ 未达标")
        cls = "ok" if rate >= 95 else ("warn" if rate >= 85 else "err")
        rows.append((
            f'<span class="k">{_esc(_GRADER_ZH.get(g, g))} · -1 precision</span>',
            f'<span class="v"><b>{rate}%</b> ({m["correct"]}/{m["denom"]}) '
            f'<span class="label-pill {cls}" style="margin-left:6px;font-size:10.5px">{status}</span></span>',
        ))
    # 有 human_overall 但 4 个 Gate 全没判过 -1：明确说明，别让面板看着像"全 0 未达标"
    if all((precision_map.get(g) or {}).get("denom", 0) == 0 for g in GATE_GRADERS):
        rows.append((
            '<span class="k">Gate -1 precision</span>',
            '<span class="v" style="color:var(--ink-3);font-weight:500">'
            '本次样本无 Gate 判 -1，暂无 -1 precision 数据</span>',
        ))
    rows_html = "".join(f'<div class="meta-row">{k}{v}</div>' for k, v in rows)

    # 不一致 case 数量（供导出按钮 badge）
    disagree_count = sum(
        1 for r in (snapshot_rows or [])
        if r.get("overallMatchesHuman") is False
    )
    export_btn = (
        f'<button type="button" id="metaExportBtn" class="export-btn meta-export-btn" '
        f'title="下载 judge overall 与 human_overall 不一致的 case 列表">'
        f'<svg width="13" height="13" viewBox="0 0 24 24" fill="none" stroke="currentColor" '
        f'stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round">'
        f'<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/>'
        f'<polyline points="7 10 12 15 17 10"/><line x1="12" y1="15" x2="12" y2="3"/></svg>'
        f'下载不一致列表<span class="disagree-badge">{disagree_count}</span>'
        f'</button>'
    )
    return f'<div class="meta-rows">{rows_html}</div><div class="meta-actions">{export_btn}</div>'


# 用例分类标签（category）→ 中文展示
_CATEGORY_ZH = {
    "standard": "标准", "edge": "模糊", "negative": "反例",
    "permission": "权限", "trial": "试跑", "exception": "异常",
    "knowledge": "知识", "other": "其它",
}
_CATEGORY_WARN = {"edge", "negative", "permission", "exception"}


def _category_pill(cat):
    """分类徽标：standard 等 → 中文 pill；空值 → 未分类（弱提示）。"""
    cat = str(cat or "").strip()
    if not cat:
        return '<span class="cat-pill cat-muted">未分类</span>'
    text = _CATEGORY_ZH.get(cat, cat)
    cls = "cat-warn" if cat in _CATEGORY_WARN else "cat-ok"
    return f'<span class="cat-pill {cls}">{_esc(text)}</span>'


def _render_snapshot_table(rows):
    if not rows:
        return '<table class="snap"><thead><tr><th>无数据</th></tr></thead></table>'
    thead = (
        '<thead><tr>'
        f'<th style="width:56px">#{_help_icon("#")}</th>'
        f'<th style="min-width:200px">Trace{_help_icon("Trace")}</th>'
        f'<th style="width:88px">分类{_help_icon("用例分类")}</th>'
        f'<th style="min-width:120px">User{_help_icon("User")}</th>'
        f'<th style="min-width:260px">Query{_help_icon("Query")}</th>'
        f'<th style="min-width:320px">Answer{_help_icon("Answer")}</th>'
        f'<th style="min-width:260px">Gate 判定（4 项）{_help_icon("Gate 判定(4 项)")}</th>'
        f'<th style="width:100px">Overall{_help_icon("Overall")}</th>'
        f'<th style="width:72px">置信{_help_icon("置信")}</th>'
        '<th style="width:76px"></th>'
        '</tr></thead>'
    )
    body_parts = []
    for idx, r in enumerate(rows, start=1):
        label = r.get("label") or LABEL_UNPARSED
        cls = _OVERALL_LABEL_CLASS.get(label, "void")
        row_cls = f"row-{cls}"
        conf = (r.get("aggregate_confidence") or "").lower()
        conf_cls = conf if conf in ("high", "mid", "low") else ""
        conf_txt = _conf_zh(conf, short=True)
        rid = r.get("resultId")
        rid_str = str(rid) if rid is not None else ""
        trace_id_str = str(r.get("traceId") or "")
        group_id_str = str(r.get("groupId") or "")
        category_str = str(r.get("category") or "").strip()
        user_str = str(r.get("user") or "")
        query = r.get("query") or "(无 query)"
        reason = r.get("reason") or "-"
        answer = r.get("answer") or ""
        case_index = r.get("caseIndex") or idx
        human_correctness = str(r.get("humanCorrectness") or "").strip()
        human_overall = r.get("humanOverall")

        # Gate 判定：4 个 grader 的 -1/0/1 压缩成小 pill 行
        per_grader = r.get("per_grader") or {}
        gate_pills = []
        for g in GATE_GRADERS:
            gr = per_grader.get(g) or {}
            s = gr.get("score")
            if s == 1:
                pcls = "ok"
                text = "1"
            elif s == 0:
                pcls = "warn"
                text = "0"
            elif s == -1:
                pcls = "err"
                text = "-1"
            else:
                pcls = "void"
                text = "—"
            gate_pills.append(
                f'<span class="gate-pill {pcls}" title="{_esc(_GRADER_ZH.get(g, g))}">'
                f'{_esc(_GRADER_ZH.get(g, g))} <b>{text}</b></span>'
            )
        gate_html = f'<div class="gate-row">{"".join(gate_pills)}</div>'

        # Overall 三值 pill
        overall = r.get("overall")
        if overall == 1:
            overall_pill = '<span class="label-pill ok">通过 · 1</span>'
        elif overall == 0:
            overall_pill = '<span class="label-pill warn">待优化 · 0</span>'
        elif overall == -1:
            overall_pill = '<span class="label-pill err">不可接受 · -1</span>'
        else:
            overall_pill = f'<span class="label-pill void">{_esc(_OVERALL_LABEL_ZH.get(label, label))}</span>'

        # Trace 单元格
        if trace_id_str:
            trace_inner = f'<code style="font-size:12px">{_esc(trace_id_str)}</code>'
            if group_id_str:
                trace_inner += f' <span style="color:var(--ink-3);font-size:11px">/ {_esc(group_id_str)}</span>'
        else:
            trace_inner = '<span style="color:var(--ink-4)">-</span>'

        # 搜索索引
        search_key = " ".join(str(x).lower() for x in [
            rid_str, trace_id_str, group_id_str, category_str, user_str, query, reason,
            label, human_correctness,
            per_grader.get("faithfulness", {}).get("label", ""),
            per_grader.get("intent_match", {}).get("label", ""),
        ])

        # 详情行
        detail_id = f"detail-{case_index}-{rid_str or idx}"
        detail_html = _render_case_detail(r)

        def _cell(inner_html, tip):
            tip_html = f'<span class="more-tip" data-tip="{_esc(tip)}">…</span>' if tip else ""
            return f'<div class="cell-line"><div class="cell-txt">{inner_html}</div>{tip_html}</div>'

        user_cell_inner = _esc(user_str) if user_str else '<span style="color:var(--ink-4)">-</span>'
        # query/answer 同一字符串会用在正文和 data-tip 两处，转义一次复用，避免重复 escape
        query_esc = _esc(query)
        answer_esc = _esc(answer)
        body_parts.append(
            f'<tr class="{row_cls}" data-search="{_esc(search_key)}" data-label="{_esc(label)}">'
            f'<td><b>{case_index}</b></td>'
            f'<td class="trace-cell">{trace_inner}</td>'
            f'<td class="cat-cell">{_category_pill(category_str)}</td>'
            f'<td class="user-cell">{user_cell_inner}</td>'
            f'<td class="q">{_cell(query_esc, query_esc)}</td>'
            f'<td class="ans">{_cell(answer_esc or "-", answer_esc)}</td>'
            f'<td>{gate_html}</td>'
            f'<td>{overall_pill}</td>'
            f'<td><span class="conf-pill {conf_cls}">{conf_txt}</span></td>'
            f'<td class="expand-col" data-target="{detail_id}"><span class="expander">详情 ▼</span></td>'
            f'</tr>'
            f'<tr class="detail-row" id="{detail_id}" hidden><td colspan="10">'
            f'{detail_html}'
            f'</td></tr>'
        )
    tbody = f'<tbody>{"".join(body_parts)}</tbody>'
    return f'<table class="snap">{thead}{tbody}</table>'


def _render_case_detail(row):
    """per-case 展开面板：7 grader 卡片 + faithfulness 逐 claim + context_relevance 逐篇 + 人工标注。"""
    per_grader = row.get("per_grader_full") or {}
    grader_models = row.get("grader_models") or {}
    reason = row.get("reason") or ""
    human_correctness = row.get("humanCorrectness") or ""
    human_overall = row.get("humanOverall")
    overall_matches_human = row.get("overallMatchesHuman")

    # 顶部 reason
    reason_html = (
        f'<div class="agg-note"><b>合成理由</b> {_esc(reason)}</div>'
        if reason else ""
    )

    # 人工标注 block
    human_html = ""
    if human_correctness or human_overall is not None or overall_matches_human is not None:
        hc_cls = "ok" if human_correctness == "正确" else ("err" if human_correctness == "错误" else "void")
        hc_pill = (
            f'<span class="label-pill {hc_cls}" style="margin-left:6px">{_esc(human_correctness)}</span>'
            if human_correctness else ""
        )
        ho_txt = "-" if human_overall is None or str(human_overall).strip() == "" else str(human_overall)
        match_txt = ""
        if overall_matches_human is not None:
            match_txt = (
                f' · <span class="{"ok-txt" if overall_matches_human else "err-txt"}">'
                f'{"judge 与人工一致 ✓" if overall_matches_human else "judge 与人工不一致 ✗"}</span>'
            )
        human_html = (
            f'<div class="human-block">'
            f'<b>human_overall</b>：{_esc(ho_txt)}{hc_pill}{match_txt}'
            f'</div>'
        )

    # 7 grader 卡片网格
    cards_html = []
    for g in ALL_GRADERS:
        gr = per_grader.get(g)
        if not isinstance(gr, dict):
            continue
        cards_html.append(_render_grader_card(g, gr, grader_models.get(g)))
    grader_grid = f'<div class="sub-title">7 grader 明细</div><div class="grader-grid">{"".join(cards_html)}</div>' if cards_html else ""

    # faithfulness 逐 claim 表
    faith = per_grader.get("faithfulness") or {}
    claims = faith.get("claims") or []
    faith_html = _render_faithfulness_claims(claims, _faithfulness_rule(faith)) if claims else ""
    if row.get("context_status") == "unrecognized":
        source = _esc(row.get("context_source") or "未知字段")
        faith_html = (f'<div class="report-note">召回格式未识别（{source}）。'
                      f'本题跳过忠实度，请复核输入格式。</div>{faith_html}')

    # 输出链接列表（AI 回答中输出的全部 URL + 验证状态）
    urls_html = _render_answer_urls(per_grader.get("link_validity"))

    # 召回原文 chunks（先取出来, context_relevance 逐篇表要用 url 映射）
    retrieved_context = row.get("retrieved_context") or []

    # context_relevance 逐篇
    ctx_rel = per_grader.get("context_relevance") or {}
    per_doc = ctx_rel.get("per_doc_labels") or []
    ctx_html = _render_per_doc_labels(per_doc, retrieved_context) if per_doc else ""

    # answer_completeness 子类型覆盖（v2）/ 子问覆盖（v1 兼容）
    ac = per_grader.get("answer_completeness") or {}
    ac_html = _render_completeness_detail(ac) if isinstance(ac, dict) and ac else ""

    # 召回原文 chunks（评估器归一化后的 retrieved_context 全文）
    chunks_html = _render_retrieved_chunks(retrieved_context) if retrieved_context else ""

    # 每个 grader 的原始 LLM 返回（raw + prompt，默认全部折叠）
    raw_html = _render_raw_outputs(per_grader)

    return f'{human_html}{reason_html}{grader_grid}{urls_html}{faith_html}{ctx_html}{ac_html}{chunks_html}{raw_html}'


def _render_grader_card(grader_flag, gr, model_version):
    """单个 grader 卡片：中文名/类型/label/score/confidence/reasoning + 关键数字。"""
    ztype = _GRADER_TYPE_ZH.get(grader_flag, "")
    type_cls = {"Gate": "gate", "Score": "score", "诊断": "diag"}.get(ztype, "")
    zname = _GRADER_ZH.get(grader_flag, grader_flag)
    score = gr.get("score")
    label = gr.get("label") or "-"
    conf = (gr.get("confidence") or "").lower()
    conf_cls = conf if conf in ("high", "mid", "low") else ""
    conf_txt = _conf_zh(conf, short=True)
    reasoning = gr.get("reasoning") or ""
    if score == 1:
        score_txt = "1"
        score_cls = "ok"
    elif score == 0:
        score_txt = "0"
        score_cls = "warn"
    elif score == -1:
        score_txt = "-1"
        score_cls = "err"
    else:
        score_txt = "—"
        score_cls = "void"

    # 关键数字行（按 grader 类型）
    kv_rows = []
    if grader_flag == "faithfulness":
        version = (gr.get("meta") or {}).get("prompt_version")
        if version:
            kv_rows.append(("版本", str(version)))
        kv_rows.append(("评分规则", _faithfulness_rule(gr)))
        if gr.get("strict_unsupported_count") is not None:
            kv_rows.append(("严格类不支持", str(gr["strict_unsupported_count"])))
        sup = gr.get("supported_rate")
        uns = gr.get("unsupported_rate")
        prt = gr.get("partial_rate")
        sim = gr.get("mean_evidence_sim")
        if sup is not None:
            kv_rows.append(("支持率", f"{sup:.2%}" if isinstance(sup, (int, float)) else "-"))
        if uns is not None:
            kv_rows.append(("不支持率", f"{uns:.2%}" if isinstance(uns, (int, float)) else "-"))
        if prt is not None:
            kv_rows.append(("部分支持", f"{prt:.2%}" if isinstance(prt, (int, float)) else "-"))
        if sim is not None:
            kv_rows.append(("mean evidence sim", f"{sim:.3f}" if isinstance(sim, (int, float)) else "-"))
        if gr.get("single_doc_evidence"):
            kv_rows.append(("孤证", "⚠ 是（进 §B.8）"))
    elif grader_flag == "answer_completeness":
        qt = gr.get("query_type")
        if qt:
            kv_rows.append(("query 类型", str(qt)))
        miss = gr.get("missing_groups")
        if miss:
            kv_rows.append(("缺失必答组", "、".join(str(x) for x in miss)))
        else:
            legacy_miss = gr.get("missing_required")
            if legacy_miss:
                kv_rows.append(("缺失必答", "、".join(str(x) for x in legacy_miss)))
        cr = gr.get("coverage_rate")
        if cr is not None:
            kv_rows.append(("必答组满足率", f"{cr:.2%}" if isinstance(cr, (int, float)) else "-"))
    elif grader_flag == "link_validity":
        vr = gr.get("valid_rate")
        if vr is not None:
            kv_rows.append(("valid_rate", f"{vr:.2%}" if isinstance(vr, (int, float)) else "-"))
    elif grader_flag == "structure_ux":
        rs = gr.get("raw_score")
        pd = gr.get("per_dim") or {}
        if rs is not None:
            kv_rows.append(("raw_score", f"{rs}/4"))
        if pd:
            kv_rows.append(("各维", " · ".join(f"{k}:{v}" for k, v in pd.items())))
    kv_html = "".join(
        f'<div class="sub-row"><span class="sub-k">{_esc(k)}</span>'
        f'<span class="sub-v">{_esc(v)}</span></div>'
        for k, v in kv_rows
    )
    model_row = (
        f'<div class="sub-row"><span class="sub-k">模型</span>'
        f'<span class="sub-v"><code>{_esc(model_version)}</code></span></div>'
        if model_version else ""
    )
    reasoning_html = (
        f'<div class="sub-row"><span class="sub-k">理由</span>'
        f'<span class="sub-v clamp" title="{_esc(reasoning)}">{_esc(reasoning)}</span></div>'
        if reasoning else ""
    )
    return (
        f'<div class="grader-card grader-{type_cls}">'
        f'<div class="sub-head">'
        f'<span class="type-pill">{_esc(ztype)}</span>'
        f'<span class="sub-name">{_esc(zname)}</span>'
        f'<span class="label-pill {score_cls}" style="font-size:11px">{score_txt}</span>'
        f'<span class="conf-pill {conf_cls}">{conf_txt}</span>'
        f'</div>'
        f'<div class="sub-hint">flag = <code>{_esc(grader_flag)}</code> · label = {_esc(label)}</div>'
        f'{kv_html}'
        f'{reasoning_html}'
        f'{model_row}'
        f'</div>'
    )


def _render_faithfulness_claims(claims, rule="以评估器的忠实度评分规则为准。"):
    """faithfulness 逐 claim 表：id / claim / 分类 / label / evidence_doc / sim / evidence 原文。

    分类列 (概念/规则/系统操作/帮助/其他) 由评估器写入 claim.category;
    历史结果无该字段时用本地启发式兜底。
    evidence 原文一列包含 LLM 抓的 evidence_span（AI 挑出的支持片段）+ 命中 chunk 全文
    折叠区块，人审无需回查召回列表。
    """
    rule_text = _esc(rule)
    rows = []
    for cl in claims:
        cid = cl.get("id") or "-"
        text = (cl.get("text") or "")[:200]
        raw_label = str(cl.get("label") or "-")
        edoc = cl.get("evidence_doc_id") or "-"
        sim = cl.get("evidence_sim")
        sim_txt = f"{sim:.3f}" if isinstance(sim, (int, float)) else "-"
        # 分类徽标: 优先读评估器写入的 category, 老数据启发式兜底
        cat = cl.get("category") or _classify_chunk("", cl.get("text") or "")
        bg, fg = _CHUNK_CAT_STYLE.get(cat, _CHUNK_CAT_STYLE["其他"])
        cat_badge = (
            f'<span class="chunk-cat" style="background:{bg};color:{fg}" '
            f'title="启发式分类,仅供快速识别">{_esc(cat)}</span>'
        )
        # 严格性是逐条断言的属性，忠实度分值由评估器按整题聚合。
        # 老数据无 strict 字段时按启发式兜底(规则/系统操作 → 严格)
        strict_val = cl.get("strict")
        if strict_val is None:
            strict_val = cat in ("规则", "系统操作")
        if strict_val:
            strict_badge = (
                '<span class="chunk-cat" style="background:#fde8e8;color:#b42318" '
                f'title="规则条款、操作路径、前提步骤或权限。缺少明确证据时标记为不支持。{rule_text}">严格</span>'
            )
        else:
            strict_badge = (
                '<span class="chunk-cat" style="background:#eef1f5;color:#5b6472" '
                'title="宽松类不支持会拉低支持率，不触发严格类扣分。">宽松</span>'
            )
        if raw_label == "支持":
            lcls = "ok"
        elif raw_label == "部分支持":
            lcls = "warn"
        elif raw_label == "不支持":
            lcls = "err"
        else:
            lcls = "void"
        # 证据原文（LLM 抓的片段 + 命中 chunk 全文）
        evi_span = str(cl.get("evidence_span") or "").strip()
        evi_doc_content = str(cl.get("evidence_doc_content") or "").strip()
        evi_doc_title = str(cl.get("evidence_doc_title") or "").strip()
        evi_doc_url = str(cl.get("evidence_doc_url") or "").strip()
        evi_parts = []
        if evi_span:
            evi_parts.append(
                f'<div class="evi-span-title">LLM 抓取的支持片段</div>'
                f'<div class="evi-span-body">{_esc(evi_span)}</div>'
            )
        if evi_doc_content:
            if evi_doc_title and evi_doc_url:
                title_html = (
                    f' · <a class="evi-doc-title evi-doc-link" href="{_esc(evi_doc_url)}" '
                    f'target="_blank" rel="noreferrer" title="打开原文链接">{_esc(evi_doc_title)}</a>'
                )
            elif evi_doc_title:
                title_html = f' · <span class="evi-doc-title">{_esc(evi_doc_title)}</span>'
            else:
                title_html = ""
            link_html = (
                f' <a class="evi-link-btn" href="{_esc(evi_doc_url)}" target="_blank" '
                f'rel="noreferrer" title="打开原文链接">原文链接</a>'
                if evi_doc_url else ""
            )
            # chunk 全文在下方「参考原始召回 chunks」区块已完整渲染一次，
            # 这里只留 300 字预览，避免同一篇原文在报告里重复内嵌 2~3 份
            evi_preview = evi_doc_content[:_MAX_RENDER_CHUNK_PREVIEW_CHARS]
            evi_more = "…" if len(evi_doc_content) > _MAX_RENDER_CHUNK_PREVIEW_CHARS else ""
            evi_parts.append(
                f'<details class="evi-chunk"><summary>命中 chunk（{len(evi_doc_content)} 字，'
                f'全文见下方召回 chunks）· <code>{_esc(edoc)}</code>{title_html}{link_html}</summary>'
                f'<pre class="evi-chunk-body">{_esc(evi_preview)}{evi_more}</pre></details>'
            )
        if not evi_parts:
            evi_html = '<span class="evi-empty">无 evidence</span>'
        else:
            evi_html = "".join(evi_parts)
        rows.append(
            f'<tr>'
            f'<td><code>{_esc(cid)}</code></td>'
            f'<td class="claim-text">{_esc(text)}</td>'
            f'<td class="cat-cell">{cat_badge}{strict_badge}</td>'
            f'<td><span class="label-pill {lcls}" style="font-size:11px">{_esc(raw_label)}</span></td>'
            f'<td><code>{_esc(edoc)}</code></td>'
            f'<td class="sim-cell">{sim_txt}</td>'
            f'<td class="evi-cell">{evi_html}</td>'
            f'</tr>'
        )
    if not rows:
        return ""
    return (
        f'<div class="sub-title">faithfulness · 逐 claim 明细（含 evidence 原文）</div>'
        f'<table class="inner-table">'
        f'<thead><tr>'
        f'<th style="width:56px">id{_help_icon("id")}</th>'
        f'<th>claim 文本{_help_icon("claim 文本")}</th>'
        f'<th style="width:130px">分类/严格性{_help_icon("分类/严格性")}</th>'
        f'<th style="width:100px">label{_help_icon("label")}</th>'
        f'<th style="width:120px">evidence_doc{_help_icon("evidence_doc")}</th>'
        f'<th style="width:88px">sim{_help_icon("sim")}</th>'
        f'<th style="min-width:280px">evidence 原文{_help_icon("evidence 原文")}</th>'
        f'</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
    )


def _render_answer_urls(link_validity_gr):
    """per-case「输出链接列表」：AI 回答中输出的全部 URL + 验证状态（若有验证结果）。

    数据源: 评估器 link_validity.extra.urls（[{url, valid, note}]，valid=None 表示
    未验证按默认有效处理）。老结果无该字段时本地从 A 字段正则兜底提取。
    """
    if not isinstance(link_validity_gr, dict):
        return ""
    extra = link_validity_gr.get("extra") or link_validity_gr or {}
    url_rows = extra.get("urls")
    has_validation = bool(extra.get("has_validation"))
    if not url_rows:
        return ""
    rows = []
    for i, it in enumerate(url_rows, 1):
        url = str(it.get("url") or "")
        valid = it.get("valid")
        note = str(it.get("note") or "")
        if valid is True:
            st = '<span class="label-pill ok" style="font-size:11px">有效</span>'
        elif valid is False:
            st = '<span class="label-pill err" style="font-size:11px">失效</span>'
        else:
            st = ('<span class="label-pill void" style="font-size:11px" '
                  'title="链接默认有效(未验证)">默认有效</span>')
        rows.append(
            f'<tr>'
            f'<td style="width:44px">{i}</td>'
            f'<td><a href="{_esc(url)}" target="_blank" rel="noreferrer" '
            f'style="word-break:break-all">{_esc(url)}</a></td>'
            f'<td style="width:96px">{st}</td>'
            f'<td style="width:220px;color:#5b6472">{_esc(note or ("—" if has_validation else "未验证"))}</td>'
            f'</tr>'
        )
    head = (
        f'<div class="sub-title">输出链接列表（{len(url_rows)} 条）{_help_icon("输出链接列表")}</div>'
        f'<table class="inner-table">'
        f'<thead><tr>'
        f'<th style="width:44px">#</th>'
        f'<th>URL</th>'
        f'<th style="width:96px">状态</th>'
        f'<th style="width:220px">说明</th>'
        f'</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
    )
    return head


def _render_per_doc_labels(per_doc_labels, retrieved_context=None):
    """context_relevance 逐篇明细：rank / doc_id / label（doc_id 旁带原文链接）。"""
    url_by_doc = {}
    if retrieved_context:
        url_by_doc = {
            str(c.get("doc_id") or ""): str(c.get("url") or "").strip()
            for c in retrieved_context if c.get("doc_id") and c.get("url")
        }
    rows = []
    for d in sorted(per_doc_labels, key=lambda x: x.get("rank") or 0):
        rank = d.get("rank") or "-"
        did = d.get("doc_id") or "-"
        lb = str(d.get("label") or "-")
        if lb == "相关":
            lcls = "ok"
        elif lb == "边缘":
            lcls = "warn"
        elif lb == "不相关":
            lcls = "err"
        else:
            lcls = "void"
        url = url_by_doc.get(str(did), "")
        if url:
            did_html = (
                f'<code>{_esc(did)}</code> '
                f'<a class="evi-link-btn" href="{_esc(url)}" target="_blank" '
                f'rel="noreferrer" title="打开原文链接">原文链接</a>'
            )
        else:
            did_html = f'<code>{_esc(did)}</code>'
        rows.append(
            f'<tr>'
            f'<td class="rank-cell">rank {_esc(rank)}</td>'
            f'<td>{did_html}</td>'
            f'<td><span class="label-pill {lcls}" style="font-size:11px">{_esc(lb)}</span></td>'
            f'</tr>'
        )
    if not rows:
        return ""
    return (
        f'<div class="sub-title">context_relevance · 召回逐篇</div>'
        f'<table class="inner-table">'
        f'<thead><tr>'
        f'<th style="width:84px">排名{_help_icon("排名")}</th>'
        f'<th>doc_id{_help_icon("doc_id")}</th>'
        f'<th style="width:100px">label{_help_icon("label")}</th>'
        f'</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
    )


# v2 范围归类清单展示映射（与评估器 KB_SUBTYPE_TAXONOMY 对齐）
KB_SUBTYPE_ZH = {
    "1.1": ("概念", "定义 / 黑话解释"),
    "1.2": ("概念", "出现范围说明 / 场景分流说明"),
    "1.3": ("概念", "相关 / 近似概念区别说明"),
    "2.1": ("规则", "明确结论 / 差异对比"),
    "2.2": ("规则", "相关规则条款内容"),
    "2.3": ("规则", "注意事项（适用场景、适用角色、风险提示、违反后果）"),
    "3.1": ("系统操作", "操作入口链接 / 路径"),
    "3.2": ("系统操作", "实操前提条件 / 步骤 / 权限获取说明"),
    "3.3": ("系统操作", "系统验证结果"),
    "4.1": ("帮助", "常见问题及应对方式 / 相近案例"),
    "4.2": ("帮助", "对接人 / 群信息"),
    "4.3": ("帮助", "转单求助路径"),
    "4.4": ("帮助", "人工咨询入口"),
    "4.5": ("帮助", "参考文档"),
    "5.0": ("其他", "其他内容"),
}


def _render_completeness_detail(ac):
    """answer_completeness · v2 分组选答覆盖（query 类型 + 必答组判定），兼容旧格式。"""
    qtype = str(ac.get("query_type") or "").strip()
    groups = ac.get("required_groups") or []
    missing_groups = [str(x) for x in (ac.get("missing_groups") or [])]
    coverage = ac.get("evidence") or []

    if not qtype and not coverage:
        # 旧格式兜底：v1 拆子问结果（sub_questions + coverage）
        subs = ac.get("sub_questions") or []
        return _render_completeness_detail_v1(subs, coverage) if subs else ""

    # 旧 v2 全量必答格式兜底：required_subtypes + missing_required → 单组
    if not groups and ac.get("required_subtypes"):
        _opts = [str(s) for s in ac["required_subtypes"]]
        _miss = [str(s) for s in (ac.get("missing_required") or [])]
        groups = [{"group": "必答1", "options": _opts, "satisfied": not _miss}]
        missing_groups = ["必答1(" + "/".join(_miss) + ")"] if _miss else []

    cov_map = {str(c.get("id") or "").strip(): c for c in coverage if isinstance(c, dict)}

    # sid → (组名, 组是否满足)
    sid_group = {}
    unsatisfied = set()
    for gi, g in enumerate(groups, 1):
        gname = str(g.get("group") or f"必答{gi}")
        satisfied = bool(g.get("satisfied"))
        if not satisfied:
            unsatisfied.add(gname)
        for s in (g.get("options") or []):
            sid_group.setdefault(str(s), (gname, satisfied))

    def _group_label(gi, g):
        gname = str(g.get("group") or f"必答{gi}")
        opts = "/".join(str(x) for x in (g.get("options") or []))
        return f"{gname}（{opts}）"

    head = ""
    if qtype:
        g_desc = "、".join(_group_label(i, g) for i, g in enumerate(groups, 1)) if groups else "-"
        miss_txt = "、".join(missing_groups) if missing_groups else "无"
        head = (
            f'<div class="sub-row" style="margin-bottom:6px">'
            f'<span class="sub-k">query 类型</span>'
            f'<span class="sub-v"><span class="label-pill ok" style="font-size:11px">{_esc(qtype)}</span>'
            f'&nbsp;&nbsp;必答组：{_esc(g_desc)}（组内至少覆盖一项）'
            f'&nbsp;&nbsp;缺失：<span class="label-pill {"err" if missing_groups else "ok"}" style="font-size:11px">{_esc(miss_txt)}</span>'
            f'</span></div>'
        )

    rows = []
    for sid, (cat, desc) in KB_SUBTYPE_ZH.items():
        cov = cov_map.get(sid) or {}
        cov_label = str(cov.get("label") or "-")
        cov_reason = (cov.get("reason") or "")[:120]
        if cov_label == "覆盖":
            lcls = "ok"
        elif cov_label == "部分覆盖":
            lcls = "warn"
        elif cov_label == "未覆盖":
            lcls = "err"
        else:
            lcls = "void"
        ginfo = sid_group.get(sid)
        if ginfo:
            gname, _g_ok = ginfo
            req_pill = (
                f'<span class="label-pill {"err" if gname in unsatisfied else "void"}" '
                f'style="font-size:10px">{_esc(gname)}</span>'
            )
        else:
            req_pill = '<span style="font-size:10px;color:#94a3b8">可答</span>'
        rows.append(
            f'<tr>'
            f'<td><code>{_esc(sid)}</code></td>'
            f'<td>{_esc(cat)}</td>'
            f'<td class="claim-text">{_esc(desc)}</td>'
            f'<td>{req_pill}</td>'
            f'<td><span class="label-pill {lcls}" style="font-size:11px">{_esc(cov_label)}</span></td>'
            f'<td>{_esc(cov_reason)}</td>'
            f'</tr>'
        )
    # 兜底：LLM 返回了清单外的 id，也展示出来
    extra_ids = [i for i in cov_map if i not in KB_SUBTYPE_ZH]
    for sid in extra_ids:
        cov = cov_map.get(sid) or {}
        rows.append(
            f'<tr>'
            f'<td><code>{_esc(sid)}</code></td><td>-</td><td class="claim-text">清单外</td>'
            f'<td><span style="font-size:10px;color:#94a3b8">-</span></td>'
            f'<td><span class="label-pill void" style="font-size:11px">{_esc(str(cov.get("label") or "-"))}</span></td>'
            f'<td>{_esc((cov.get("reason") or "")[:120])}</td>'
            f'</tr>'
        )
    return (
        f'<div class="sub-title">answer_completeness · 必答组覆盖（v2 · 分组选答）</div>'
        f'{head}'
        f'<table class="inner-table">'
        f'<thead><tr>'
        f'<th style="width:48px">id{_help_icon("id")}</th>'
        f'<th style="width:72px">归类</th>'
        f'<th>包含内容{_help_icon("子问")}</th>'
        f'<th style="width:56px">必答</th>'
        f'<th style="width:88px">覆盖{_help_icon("覆盖")}</th>'
        f'<th>覆盖理由{_help_icon("覆盖理由")}</th>'
        f'</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
    )


def _render_completeness_detail_v1(sub_questions, coverage):
    """v1 兼容：answer_completeness · 子问 + 覆盖判定。"""
    cov_map = {c.get("id"): c for c in (coverage or []) if isinstance(c, dict)}
    rows = []
    for sq in sub_questions:
        sid = sq.get("id") or "-"
        text = sq.get("text") or ""
        cov = cov_map.get(sid) or {}
        cov_label = str(cov.get("label") or "-")
        cov_reason = (cov.get("reason") or "")[:120]
        if cov_label == "覆盖":
            lcls = "ok"
        elif cov_label == "部分覆盖":
            lcls = "warn"
        elif cov_label == "未覆盖":
            lcls = "err"
        else:
            lcls = "void"
        rows.append(
            f'<tr>'
            f'<td><code>{_esc(sid)}</code></td>'
            f'<td class="claim-text">{_esc(text)}</td>'
            f'<td><span class="label-pill {lcls}" style="font-size:11px">{_esc(cov_label)}</span></td>'
            f'<td>{_esc(cov_reason)}</td>'
            f'</tr>'
        )
    if not rows:
        return ""
    return (
        f'<div class="sub-title">answer_completeness · 子问覆盖</div>'
        f'<table class="inner-table">'
        f'<thead><tr>'
        f'<th style="width:56px">id{_help_icon("id")}</th>'
        f'<th>子问{_help_icon("子问")}</th>'
        f'<th style="width:100px">覆盖{_help_icon("覆盖")}</th>'
        f'<th>覆盖理由{_help_icon("覆盖理由")}</th>'
        f'</tr></thead>'
        f'<tbody>{"".join(rows)}</tbody></table>'
    )


def _render_retrieved_chunks(retrieved_context):
    """召回原文 chunks：按 rank 展示 doc_id / title / rank / content 全文（可折叠）。

    评估器归一化后的 retrieved_context 一定有 doc_id/content/rank，title/url 可能空。
    默认每个 chunk 折叠，展开看全文；量大时也不会把面板一次撑爆。
    """
    rows = []
    for c in sorted(retrieved_context, key=lambda x: x.get("rank") or 0):
        rank = c.get("rank") or "-"
        did = c.get("doc_id") or "-"
        title = str(c.get("title") or "").strip()
        content = str(c.get("content") or "").strip()
        url = str(c.get("url") or "").strip()
        preview = content[:80] + ("…" if len(content) > 80 else "")
        head_parts = [
            f'<span class="chunk-rank">rank {_esc(rank)}</span>',
            f'<code>{_esc(did)}</code>',
        ]
        if title:
            if url:
                head_parts.append(
                    f'<a class="chunk-title chunk-title-link" href="{_esc(url)}" target="_blank" '
                    f'rel="noreferrer" title="打开原文链接">{_esc(title)}</a>'
                )
            else:
                head_parts.append(f'<span class="chunk-title">{_esc(title)}</span>')
        if url:
            head_parts.append(
                f'<a class="chunk-url" href="{_esc(url)}" target="_blank" rel="noreferrer">链接</a>'
            )
        head_parts.append(f'<span class="chunk-preview">{_esc(preview)}</span>')
        rows.append(
            f'<details class="chunk-item">'
            f'<summary>{"".join(head_parts)}</summary>'
            f'<pre class="chunk-body">{_esc(content)}</pre>'
            f'</details>'
        )
    return (
        f'<div class="sub-title">参考原始召回 chunks · 共 {len(retrieved_context)} 篇</div>'
        f'<div class="chunk-list">{"".join(rows)}</div>'
    )


# prompt 单条最多渲染字数：prompt 内通常含整篇召回 + 回答，全量内嵌会让报告体积翻倍
_MAX_RENDER_PROMPT_CHARS = 2000
# faithfulness 逐 claim 的 chunk 预览字数：全文由下方「参考原始召回 chunks」统一渲染
_MAX_RENDER_CHUNK_PREVIEW_CHARS = 300


def _render_raw_outputs(per_grader):
    """每个 grader 的原始 LLM 返回（stage / model / raw / prompt），默认折叠。

    数据来源：评估器 per_grader[g].raw_outputs 列表——faithfulness / context_relevance
    是 1+M / K 条，其他 grader 通常 1 条。prompt 全文可能几千字，故套两层 details：
    外层按 grader 折叠、内层按 stage 折叠，prompt 再单独一个 details 藏起来。
    单条 prompt 只渲染前 _MAX_RENDER_PROMPT_CHARS 字：prompt 里通常是整篇召回 + 回答，
    全量内嵌会让报告体积翻倍，而排查定位只需开头这段。
    """
    blocks = []
    for g in ALL_GRADERS:
        gr = per_grader.get(g)
        if not isinstance(gr, dict):
            continue
        raw_outputs = gr.get("raw_outputs") or []
        if not raw_outputs:
            continue
        stage_html_parts = []
        for ro in raw_outputs:
            if not isinstance(ro, dict):
                continue
            stage = str(ro.get("stage") or "-")
            model = str(ro.get("model") or "-")
            latency = ro.get("latency_ms") or 0
            raw = ro.get("raw")
            err = ro.get("error")
            prompt = ro.get("prompt") or ""
            head = (
                f'<span class="ro-stage">{_esc(stage)}</span>'
                f'<span class="ro-model"><code>{_esc(model)}</code></span>'
                f'<span class="ro-latency">{_esc(latency)} ms</span>'
            )
            if err:
                body_head = f'<div class="ro-err">调用失败：{_esc(err)}</div>'
                raw_block = ""
            else:
                body_head = ""
                raw_text = raw if raw is not None else "(无返回)"
                raw_block = (
                    f'<div class="ro-sec-title">模型原始返回 raw</div>'
                    f'<pre class="ro-raw">{_esc(raw_text)}</pre>'
                )
            prompt_total = len(prompt)
            prompt_shown = prompt[:_MAX_RENDER_PROMPT_CHARS]
            trunc_note = (
                f"，仅展示前 {_MAX_RENDER_PROMPT_CHARS} 字"
                if prompt_total > _MAX_RENDER_PROMPT_CHARS else ""
            )
            prompt_block = (
                f'<details class="ro-prompt-fold">'
                f'<summary>展开发送给模型的 prompt（{prompt_total} 字{trunc_note}）</summary>'
                f'<pre class="ro-prompt">{_esc(prompt_shown)}</pre>'
                f'</details>'
                if prompt else ""
            )
            stage_html_parts.append(
                f'<details class="ro-stage-item">'
                f'<summary>{head}</summary>'
                f'{body_head}{raw_block}{prompt_block}'
                f'</details>'
            )
        if not stage_html_parts:
            continue
        blocks.append(
            f'<details class="ro-grader">'
            f'<summary><b>{_esc(_GRADER_ZH.get(g, g))}</b> · <code>{_esc(g)}</code> · '
            f'{len(raw_outputs)} 次调用</summary>'
            f'<div class="ro-stage-list">{"".join(stage_html_parts)}</div>'
            f'</details>'
        )
    if not blocks:
        return ""
    return (
        f'<div class="sub-title">模型原始 LLM 调用记录 · 逐 grader 逐 stage 折叠</div>'
        f'<div class="ro-list">{"".join(blocks)}</div>'
    )


# ============================================================================
# CSS & JS
# ============================================================================

def _report_css():
    return """
:root {
  --brand:#d9382c; --brand-strong:#b92b20; --brand-wash:#fdeceb; --brand-ring:rgba(217,56,44,.28);
  --page:#f4f5f7; --surface:#fff; --surface-2:#fbfbfc; --topbar:#fff;
  --ink:#1d2129; --ink-2:#4e5969; --ink-3:#86909c; --ink-4:#c9cdd4;
  --line:#e5e6eb; --line-2:#f0f1f3; --line-strong:#d4d6db;
  --ok:#16a34a; --ok-wash:#e8f6ec; --ok-ink:#12813c;
  --err:#dc2626; --err-wash:#fdecec; --err-ink:#c11c1c;
  --warn:#e0920a; --warn-wash:#fdf3e2; --warn-ink:#9a6206;
  --void:#94a3b8; --void-wash:#eef1f4; --void-ink:#5b6673;
  --shadow-sm:0 1px 2px rgba(29,33,41,.04),0 1px 3px rgba(29,33,41,.06);
  --shadow-md:0 4px 12px rgba(29,33,41,.08),0 2px 4px rgba(29,33,41,.05);
  --shadow-pop:0 8px 24px rgba(29,33,41,.15);
  --r-sm:4px; --r:6px; --r-lg:10px; --r-pill:999px;
  --z-dropdown:80;
  --font:"PingFang SC","Microsoft YaHei",system-ui,-apple-system,"Segoe UI",Roboto,"Helvetica Neue",Arial,sans-serif;
}
*{box-sizing:border-box}
html,body{margin:0;padding:0}
body{font-family:var(--font);background:var(--page);color:var(--ink);font-size:14px;line-height:1.5;-webkit-font-smoothing:antialiased}
.app{display:flex;flex-direction:column}
.topbar{height:56px;background:var(--topbar);border-bottom:1px solid var(--line);display:flex;align-items:center;gap:12px;padding:0 20px;position:sticky;top:0;z-index:100}
.brand-logo{display:flex;align-items:center;gap:9px;padding-right:20px}
.brand-logo .mark{width:26px;height:26px;border-radius:7px;background:linear-gradient(135deg,#e8483c,var(--brand-strong));display:grid;place-items:center;box-shadow:0 2px 6px var(--brand-ring)}
.brand-logo .mark svg{width:15px;height:15px}
.brand-logo .name{font-size:17px;font-weight:800;letter-spacing:-0.02em;color:var(--ink)}
.brand-logo .name b{color:var(--brand)}
.topnav .crumb{color:var(--ink-2);font-size:13.5px;font-weight:600}
.spacer{flex:1}
.updated-note{font-size:12px;color:var(--ink-3);display:flex;align-items:center;gap:6px}
.updated-note .dot{width:6px;height:6px;border-radius:50%;background:var(--ok);box-shadow:0 0 0 3px var(--ok-wash)}

.main{padding:22px 26px 40px;max-width:1780px;margin:0 auto;width:100%}
.page-head{display:flex;align-items:baseline;gap:12px;margin-bottom:14px}
.page-head h1{font-size:20px;font-weight:700;margin:0;letter-spacing:-0.01em}
.page-head .sub{color:var(--ink-3);font-size:13px}
.report-note{background:var(--surface);border:1px solid var(--line);border-left:3px solid var(--brand);border-radius:var(--r);padding:10px 14px;color:var(--ink-2);font-size:13px;margin-bottom:16px;box-shadow:var(--shadow-sm)}

.kpi-row{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px;margin-bottom:16px}
.kpi{background:var(--surface);border:1px solid var(--line);border-radius:var(--r-lg);padding:16px 18px;box-shadow:var(--shadow-sm);position:relative;overflow:hidden;transition:box-shadow .18s,transform .18s}
/* 卡片本身 overflow:hidden 是为了 accent 侧条不越界; 但 hover 时需要让 tooltip 溢出可见 */
.kpi:has(.mhelp:hover),.kpi:has(.mhelp:focus-within){overflow:visible;z-index:5}
.panel:has(.mhelp:hover),.panel:has(.mhelp:focus-within){overflow:visible;z-index:5}
.table-panel:has(.mhelp:hover),.table-panel:has(.mhelp:focus-within){overflow:visible;z-index:5}
.kpi:hover{box-shadow:var(--shadow-md);transform:translateY(-1px)}
.kpi .k-top{display:flex;align-items:flex-start;justify-content:space-between;gap:8px;margin-bottom:10px;flex-wrap:wrap}
.kpi .k-label{font-size:13px;color:var(--ink-2);font-weight:600}
.kpi .k-sub{font-size:11px;color:var(--ink-3)}
.kpi .k-val{font-size:30px;font-weight:750;letter-spacing:-0.02em;line-height:1.05;font-variant-numeric:tabular-nums}
.kpi .k-val .unit{font-size:16px;font-weight:600;color:var(--ink-3);margin-left:2px}
.kpi .k-foot{margin-top:9px;font-size:12px;color:var(--ink-3)}
.kpi.accent-ok::after,.kpi.accent-err::after,.kpi.accent-warn::after,.kpi.accent-total::after{content:"";position:absolute;left:0;top:0;bottom:0;width:3px}
.kpi.accent-ok::after{background:var(--ok)}
.kpi.accent-err::after{background:var(--err)}
.kpi.accent-warn::after{background:var(--warn)}
.kpi.accent-total::after{background:#2563c9}

.grid-2{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin-bottom:16px}
.panel{background:var(--surface);border:1px solid var(--line);border-radius:var(--r-lg);box-shadow:var(--shadow-sm);display:flex;flex-direction:column;margin-bottom:16px}
.panel-head{display:flex;align-items:center;justify-content:space-between;padding:15px 18px 6px}
.panel-head h3{font-size:14.5px;font-weight:700;margin:0}
.panel-head .p-sub{font-size:12px;color:var(--ink-3);margin-top:2px}
.panel-body{padding:8px 16px 18px}

.donut-wrap{display:flex;align-items:center;gap:16px;flex-wrap:wrap}
.donut-svg{width:220px;height:220px;flex:none}
.donut-legend{display:flex;flex-direction:column;gap:6px;font-size:13px;color:var(--ink-2);flex:1;min-width:200px}
.donut-legend .lg-item{display:flex;align-items:center;gap:8px}
.donut-legend .sw{width:10px;height:10px;border-radius:3px}
.donut-legend .lg-name{flex:1}
.donut-legend .lg-count{font-variant-numeric:tabular-nums;font-weight:700;color:var(--ink)}
.donut-legend .lg-pct{color:var(--ink-3);font-size:12px;min-width:52px;text-align:right}

.signal-list{display:flex;flex-direction:column;gap:10px}
.signal-row{display:flex;align-items:center;gap:10px}
.signal-row .lab{width:80px;font-size:13px;color:var(--ink-2);display:flex;align-items:center;gap:6px}
.signal-row .bar{flex:1;height:8px;background:var(--line-2);border-radius:var(--r-pill);overflow:hidden}
.signal-row .bar>span{display:block;height:100%;border-radius:var(--r-pill)}
.signal-row .val{width:100px;text-align:right;font-variant-numeric:tabular-nums;font-size:12.5px;color:var(--ink)}
.type-pill{display:inline-block;font-size:10px;font-weight:700;color:var(--ink-3);background:var(--line-2);padding:1px 6px;border-radius:var(--r-sm);vertical-align:middle}

.stat-grid{display:grid;grid-template-columns:repeat(2,1fr);gap:10px}
.stat{background:var(--surface-2);border:1px solid var(--line);border-radius:var(--r);padding:10px 12px}
.stat-v{font-size:22px;font-weight:750;letter-spacing:-0.02em;font-variant-numeric:tabular-nums;color:var(--ink)}
.stat-v .stat-u{font-size:13px;color:var(--ink-3);margin-left:2px;font-weight:600}
.stat-l{font-size:12.5px;color:var(--ink-2);font-weight:600;margin-top:2px}
.stat-d{font-size:11.5px;color:var(--ink-3);margin-top:4px;line-height:1.4}

.suspect-block{margin-top:12px;padding:10px 12px;background:var(--warn-wash);border-left:3px solid var(--warn);border-radius:var(--r)}
.suspect-title{font-size:12.5px;font-weight:700;color:var(--warn-ink);margin-bottom:4px}
.suspect-body{font-size:12.5px;color:var(--ink-2)}
.suspect-pct{color:var(--warn-ink);font-weight:700}
.suspect-detail{color:var(--ink-3);margin-left:8px;font-size:11.5px}

.meta-rows{display:flex;flex-direction:column;gap:8px}
.meta-row{display:flex;justify-content:space-between;align-items:center;font-size:13px;padding:8px 10px;background:var(--surface-2);border-radius:var(--r);gap:8px}
.meta-row .k{color:var(--ink-2)}
.meta-row .v{font-weight:600;color:var(--ink);font-variant-numeric:tabular-nums;text-align:right}
.meta-row .v b{font-weight:750}
.meta-hint{font-size:11.5px;color:var(--ink-3);margin-top:4px;line-height:1.5}
.meta-actions{margin-top:10px;display:flex;justify-content:flex-end}
.meta-export-btn{font-size:12px;padding:5px 10px}
.meta-export-btn .disagree-badge{display:inline-block;margin-left:6px;padding:1px 7px;border-radius:var(--r-pill);background:rgba(255,255,255,0.22);font-size:11px;font-weight:700;font-variant-numeric:tabular-nums}

.table-panel{background:var(--surface);border:1px solid var(--line);border-radius:var(--r-lg);box-shadow:var(--shadow-sm);padding:0 0 12px}
.tp-head{display:flex;justify-content:space-between;align-items:center;padding:14px 18px 10px;border-bottom:1px solid var(--line-2);gap:12px;flex-wrap:wrap}
.tp-head h3{font-size:14.5px;font-weight:700;margin:0}
.tp-tools{display:flex;align-items:center;gap:10px;flex-wrap:wrap}
.label-filter{position:relative}
.lf-toggle{display:inline-flex;align-items:center;gap:6px;padding:6px 10px;border:1px solid var(--line);border-radius:var(--r);background:var(--surface);font-size:13px;color:var(--ink);cursor:pointer;font-family:inherit;white-space:nowrap}
.lf-toggle:hover{border-color:var(--brand)}
.lf-toggle.on{border-color:var(--brand);background:var(--brand-wash);color:var(--brand)}
.lf-menu{position:absolute;top:calc(100% + 4px);right:0;z-index:var(--z-dropdown);min-width:180px;background:var(--surface);border:1px solid var(--line);border-radius:var(--r);box-shadow:var(--shadow-md);padding:8px 6px}
.lf-actions{display:flex;gap:6px;padding:2px 6px 6px;border-bottom:1px solid var(--line-2);margin-bottom:6px}
.lf-act{flex:1;font-size:11.5px;font-weight:600;padding:4px 8px;border:1px solid var(--line);border-radius:var(--r-sm);background:var(--surface);color:var(--ink-2);cursor:pointer;font-family:inherit}
.lf-act:hover{border-color:var(--brand);color:var(--brand)}
.lf-item{display:flex;align-items:center;gap:8px;padding:5px 8px;border-radius:var(--r-sm);cursor:pointer;user-select:none}
.lf-item:hover{background:var(--surface-2)}
.lf-item input{cursor:pointer;margin:0}
.count-pill{display:inline-block;font-size:11px;font-weight:700;color:var(--brand);background:var(--brand-wash);padding:2px 8px;border-radius:var(--r-pill);margin-left:8px;vertical-align:middle}
.search-inp{border:1px solid var(--line);border-radius:var(--r);background:var(--surface);padding:6px 10px;font-size:13px;width:280px}
.search-inp:focus{outline:none;border-color:var(--brand);box-shadow:0 0 0 3px var(--brand-ring)}
.export-btn{display:inline-flex;align-items:center;gap:6px;padding:6px 12px;border:1px solid var(--brand);border-radius:var(--r);background:var(--brand);color:#fff;font-size:13px;font-weight:600;cursor:pointer;font-family:inherit;white-space:nowrap;transition:background .18s,box-shadow .18s}
.export-btn:hover{background:var(--brand-strong);box-shadow:0 2px 6px var(--brand-ring)}
.export-btn:active{transform:translateY(1px)}
.export-btn svg{flex:none}
.tbl-wrap{overflow-x:auto;position:relative}
table.snap{width:100%;min-width:1720px;border-collapse:collapse;font-size:13px;table-layout:auto}
table.snap thead th{position:sticky;top:0;background:var(--surface-2);color:var(--ink-2);font-weight:600;padding:12px 16px;text-align:left;border-bottom:1px solid var(--line);white-space:nowrap;font-size:12.5px}
table.snap tbody td{padding:14px 16px;border-bottom:1px solid var(--line-2);vertical-align:middle;overflow:visible}
table.snap tbody tr{border-left:3px solid transparent}
table.snap tbody tr.row-ok{border-left-color:var(--ok)}
table.snap tbody tr.row-err{border-left-color:var(--err)}
table.snap tbody tr.row-warn{border-left-color:var(--warn)}
table.snap tbody tr.row-void{border-left-color:var(--void)}
table.snap tbody tr:hover{background:var(--surface-2)}
.cell-line{display:flex;align-items:center;gap:6px;min-width:0}
.cell-txt{flex:1;min-width:0;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.more-tip{flex:none;display:none;width:22px;height:20px;line-height:18px;text-align:center;border:1px solid var(--line);border-radius:var(--r-sm);background:var(--surface);color:var(--brand);font-weight:700;font-size:12px;cursor:help;user-select:none;position:relative}
.more-tip.on{display:inline-block}
.more-tip:hover{background:var(--brand);color:#fff;border-color:var(--brand)}
table.snap .q{max-width:340px}
table.snap .ans{max-width:440px;color:var(--ink-2);font-size:12.5px}
table.snap .trace-cell{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12.5px;color:var(--ink);white-space:nowrap}
table.snap .trace-cell code{background:var(--surface-2);padding:1px 6px;border-radius:var(--r-sm);color:var(--brand)}
table.snap .cat-cell{white-space:nowrap;text-align:center}
.cat-pill{display:inline-block;padding:2px 8px;border-radius:999px;font-size:11.5px;font-weight:600;line-height:1.5;white-space:nowrap}
.cat-pill.cat-ok{color:var(--ok-ink);background:var(--ok-wash)}
.cat-pill.cat-warn{color:var(--warn-ink);background:var(--warn-wash)}
.cat-pill.cat-muted{color:var(--ink-4);background:var(--surface-2)}
table.snap .user-cell{color:var(--ink);font-size:12.5px;white-space:nowrap;font-weight:500}
table.snap td.expand-col{text-align:center;padding:8px 4px;cursor:pointer;overflow:visible}
table.snap td.expand-col:hover{background:var(--brand-wash)}
.floating-tip{position:fixed;z-index:99999;max-width:640px;min-width:240px;padding:10px 14px;background:#1d2129;color:#fff;font-size:12.5px;line-height:1.6;border-radius:var(--r);box-shadow:var(--shadow-pop);white-space:pre-wrap;word-break:break-word;text-align:left;user-select:text;cursor:text;pointer-events:auto;display:none}
.floating-tip.on{display:block}
.floating-tip::selection{background:var(--brand)}
.label-pill{display:inline-block;font-size:11.5px;font-weight:700;padding:2px 8px;border-radius:var(--r-pill);white-space:nowrap}
.label-pill.ok{color:var(--ok-ink);background:var(--ok-wash)}
.label-pill.err{color:var(--err-ink);background:var(--err-wash)}
.label-pill.warn{color:var(--warn-ink);background:var(--warn-wash)}
.label-pill.void{color:var(--void-ink);background:var(--void-wash)}
.conf-pill{display:inline-block;font-size:11px;font-weight:700;padding:1px 6px;border-radius:var(--r-pill);color:var(--ink-2);background:var(--line-2)}
.conf-pill.high{color:var(--ok-ink);background:var(--ok-wash)}
.conf-pill.mid{color:var(--warn-ink);background:var(--warn-wash)}
.conf-pill.low{color:var(--err-ink);background:var(--err-wash)}

/* Gate 判定压缩行：4 个 grader 一行 pill */
.gate-row{display:flex;flex-wrap:wrap;gap:4px 6px}
.gate-pill{display:inline-flex;align-items:center;gap:4px;font-size:10.5px;font-weight:600;padding:2px 6px;border-radius:var(--r-sm);white-space:nowrap;color:var(--ink-2);background:var(--line-2)}
.gate-pill.ok{color:var(--ok-ink);background:var(--ok-wash)}
.gate-pill.err{color:var(--err-ink);background:var(--err-wash)}
.gate-pill.warn{color:var(--warn-ink);background:var(--warn-wash)}
.gate-pill.void{color:var(--void-ink);background:var(--void-wash)}
.gate-pill b{font-variant-numeric:tabular-nums;font-weight:800}

.expander{cursor:pointer;color:var(--brand);font-size:12.5px;user-select:none;white-space:nowrap}
.expander:hover{text-decoration:underline}
.detail-row td{background:var(--surface-2);padding:14px 22px;color:var(--ink-2);font-size:12.5px;position:sticky;left:0;right:0}
.agg-note{margin:0 0 10px 0;padding:8px 12px;background:var(--brand-wash);border-left:3px solid var(--brand);border-radius:var(--r);color:var(--ink);font-size:12.5px}
.agg-note b{color:var(--brand);margin-right:4px}
.human-block{margin:0 0 10px 0;padding:8px 12px;background:var(--surface);border:1px solid var(--line);border-left:3px solid var(--ok);border-radius:var(--r);color:var(--ink-2);font-size:12.5px}
.human-block b{color:var(--ink);margin-right:4px}
.ok-txt{color:var(--ok-ink);font-weight:700}
.err-txt{color:var(--err-ink);font-weight:700}

.sub-title{margin:12px 0 6px;font-weight:700;color:var(--ink);font-size:13px}
.grader-grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:10px}
.grader-card{background:var(--surface);border:1px solid var(--line);border-left:3px solid var(--brand);border-radius:var(--r);padding:10px 12px;font-size:12.5px;min-width:0;overflow:hidden}
.grader-card:has(.mhelp:hover),.grader-card:has(.mhelp:focus-within){overflow:visible;z-index:5}
.grader-card.grader-gate{border-left-color:var(--brand)}
.grader-card.grader-score{border-left-color:#2563c9}
.grader-card.grader-diag{border-left-color:var(--void)}
.grader-card .sub-head{display:flex;align-items:center;gap:8px;margin-bottom:4px;min-width:0;flex-wrap:wrap}
.grader-card .sub-name{font-weight:700;color:var(--ink);flex:1;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.grader-card .sub-hint{color:var(--ink-3);font-size:11.5px;margin-bottom:6px}
.grader-card .sub-hint code{background:var(--surface-2);padding:1px 5px;border-radius:var(--r-sm);color:var(--brand);font-size:11px}
.grader-card .sub-row{display:flex;gap:8px;padding:3px 0;min-width:0}
.grader-card .sub-k{color:var(--ink-3);min-width:96px;font-weight:600;font-size:12px;flex:none}
.grader-card .sub-v{color:var(--ink);flex:1;word-break:break-word;min-width:0;overflow-wrap:anywhere}
.grader-card .sub-v.clamp{display:-webkit-box;-webkit-line-clamp:2;-webkit-box-orient:vertical;overflow:hidden;cursor:pointer;position:relative}
.grader-card .sub-v.clamp.expanded{display:block;-webkit-line-clamp:unset}
.grader-card .sub-v code{background:var(--surface-2);padding:1px 6px;border-radius:var(--r-sm);font-size:11.5px;color:var(--brand);word-break:break-all}

table.inner-table{width:100%;border-collapse:collapse;font-size:12.5px;background:var(--surface);border:1px solid var(--line);border-radius:var(--r);overflow:hidden;margin-top:6px}
/* hover ? 图标时让 tooltip 溢出 (原本 overflow:hidden 是为圆角) */
table.inner-table:has(.mhelp:hover),table.inner-table:has(.mhelp:focus-within){overflow:visible}
table.inner-table th{background:var(--surface-2);color:var(--ink-2);font-weight:600;padding:6px 10px;text-align:left;font-size:11.5px;border-bottom:1px solid var(--line)}
table.inner-table td{padding:6px 10px;border-bottom:1px solid var(--line-2);vertical-align:top;color:var(--ink)}
table.inner-table tr:last-child td{border-bottom:none}
table.inner-table td code{background:var(--surface-2);padding:1px 5px;border-radius:var(--r-sm);color:var(--brand);font-size:11.5px}
table.inner-table td.claim-text{color:var(--ink);word-break:break-word;line-height:1.5;max-width:520px}
table.inner-table td.sim-cell{font-variant-numeric:tabular-nums;color:var(--ink-2)}
table.inner-table td.rank-cell{font-variant-numeric:tabular-nums;color:var(--ink-3);white-space:nowrap}

/* evidence 单元格：LLM 抓的片段 + 命中 chunk 全文折叠 */
table.inner-table td.evi-cell{max-width:520px;word-break:break-word;padding-top:8px;padding-bottom:8px}
.evi-span-title{font-size:11px;color:var(--ink-3);font-weight:600;margin-bottom:2px}
.evi-span-body{font-size:12px;color:var(--ink);background:var(--ok-wash);border-left:2px solid var(--ok);padding:5px 8px;border-radius:var(--r-sm);line-height:1.55;white-space:pre-wrap;word-break:break-word}
details.evi-chunk{margin-top:6px;border:1px solid var(--line);border-radius:var(--r-sm);background:var(--surface-2);overflow:hidden}
details.evi-chunk>summary{cursor:pointer;padding:4px 8px;font-size:11.5px;color:var(--ink-2);user-select:none;list-style:none}
details.evi-chunk>summary::-webkit-details-marker{display:none}
details.evi-chunk>summary:hover{background:var(--brand-wash);color:var(--brand)}
details.evi-chunk>summary code{background:var(--surface);padding:1px 5px;border-radius:var(--r-sm);color:var(--brand)}
.evi-chunk-body{margin:0;padding:8px 10px;font-size:12px;line-height:1.6;background:var(--surface);color:var(--ink);border-top:1px solid var(--line-2);white-space:pre-wrap;word-break:break-word;max-height:360px;overflow:auto;font-family:inherit}
.evi-doc-title{color:var(--ink-3)}
.evi-empty{color:var(--ink-4);font-size:11.5px}

/* 召回原文 chunks 折叠列表 */
.chunk-list{display:flex;flex-direction:column;gap:6px;margin-top:4px}
details.chunk-item{border:1px solid var(--line);border-radius:var(--r);background:var(--surface);overflow:hidden}
details.chunk-item>summary{cursor:pointer;padding:8px 12px;font-size:12.5px;color:var(--ink-2);display:flex;flex-wrap:wrap;align-items:center;gap:8px;user-select:none;list-style:none;background:var(--surface-2)}
details.chunk-item>summary::-webkit-details-marker{display:none}
details.chunk-item>summary::before{content:"▸";color:var(--ink-3);font-size:10px;margin-right:2px;transition:transform .15s}
details.chunk-item[open]>summary::before{transform:rotate(90deg)}
details.chunk-item>summary:hover{background:var(--brand-wash);color:var(--brand)}
details.chunk-item .chunk-rank{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:11.5px;color:var(--ink-3);white-space:nowrap}
details.chunk-item summary code{background:var(--surface);padding:1px 6px;border-radius:var(--r-sm);color:var(--brand);font-size:11.5px}
.chunk-title{font-weight:600;color:var(--ink);font-size:12.5px}
.chunk-title-link{color:var(--brand);text-decoration:none}
.chunk-title-link:hover{text-decoration:underline}
.chunk-url{margin-left:auto;color:var(--brand);font-size:11.5px;text-decoration:none;white-space:nowrap}
.chunk-url:hover{text-decoration:underline}
.evi-doc-link{color:var(--brand);text-decoration:none;font-weight:600}
.evi-doc-link:hover{text-decoration:underline}
.evi-link-btn{display:inline-block;margin-left:6px;padding:0 6px;font-size:10.5px;line-height:1.6;color:var(--brand);background:var(--brand-wash);border-radius:var(--r-sm);text-decoration:none;white-space:nowrap;vertical-align:middle}
.evi-link-btn:hover{background:var(--brand);color:#fff}
.chunk-preview{color:var(--ink-3);font-size:11.5px;font-weight:400;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;flex:1;min-width:0}
.chunk-body{margin:0;padding:10px 14px;font-size:12.5px;line-height:1.65;background:var(--surface);color:var(--ink);border-top:1px solid var(--line-2);white-space:pre-wrap;word-break:break-word;max-height:520px;overflow:auto;font-family:inherit}
/* chunk 分类徽标 (概念 / 规则 / 系统操作 / 帮助 / 其他) —— 启发式打标, 供快速识别 */
.chunk-cat{display:inline-flex;align-items:center;padding:1px 8px;border-radius:10px;font-size:11px;font-weight:600;line-height:1.5;letter-spacing:.02em;white-space:nowrap}
.chunk-cat-dist{display:flex;flex-wrap:wrap;gap:6px;margin:4px 0 8px}
.chunk-cat-tally{display:inline-flex;align-items:center;padding:1px 8px;border-radius:10px;font-size:11px;font-weight:600;line-height:1.6}

/* 指标含义悬浮问号 tooltip */
.mhelp{display:inline-flex;align-items:center;justify-content:center;position:relative;margin-left:5px;vertical-align:middle;cursor:help}
.mhelp-icon{display:inline-flex;align-items:center;justify-content:center;width:14px;height:14px;border-radius:50%;border:1px solid var(--ink-4);color:var(--ink-3);font-size:10px;font-weight:700;line-height:1;background:var(--surface);transition:background .15s,color .15s,border-color .15s}
.mhelp:hover .mhelp-icon,.mhelp:focus .mhelp-icon{background:var(--brand);color:#fff;border-color:var(--brand)}
.mtip{position:absolute;top:calc(100% + 8px);left:50%;transform:translateX(-50%) translateY(4px);min-width:260px;max-width:420px;padding:10px 12px;background:#0f172a;color:#e2e8f0;border-radius:6px;font-size:12px;line-height:1.55;font-weight:400;letter-spacing:normal;box-shadow:0 6px 20px rgba(15,23,42,.28);opacity:0;visibility:hidden;transition:opacity .15s,transform .15s,visibility .15s;pointer-events:none;z-index:99999;white-space:normal;text-align:left}
.mtip::before{content:"";position:absolute;top:-5px;left:50%;transform:translateX(-50%) rotate(45deg);width:8px;height:8px;background:#0f172a}
.mhelp:hover .mtip,.mhelp:focus .mtip,.mhelp:focus-within .mtip{opacity:1;visibility:visible;transform:translateX(-50%) translateY(0);pointer-events:auto}
.mtip .mtip-desc{color:#f8fafc;font-weight:600;margin-bottom:6px;font-size:12.5px}
.mtip .mtip-row{display:flex;gap:6px;margin-top:4px}
.mtip .mtip-k{color:#94a3b8;flex-shrink:0;font-weight:600}
.mtip .mtip-v{color:#cbd5e1;word-break:break-word}
/* 问号 tooltip portal：JS hover 时把 .mtip 挂到 body 级 fixed 容器，
   规避祖先 overflow(横向滚动容器 .tbl-wrap 等) 裁剪与 stacking 上下文遮挡 */
#mtip-portal{position:fixed;left:0;top:0;z-index:2147483000;pointer-events:none}
#mtip-portal .mtip{position:static;opacity:1;visibility:visible;transform:none;transition:none;display:block;min-width:240px;max-width:440px}
#mtip-portal.above .mtip::before{top:auto;bottom:-5px}

/* 模型原始 LLM 调用记录：grader 折叠 → stage 折叠 → prompt 折叠 */
.ro-list{display:flex;flex-direction:column;gap:8px}
details.ro-grader{border:1px solid var(--line);border-radius:var(--r);background:var(--surface);overflow:hidden}
details.ro-grader>summary{cursor:pointer;padding:9px 14px;font-size:12.5px;color:var(--ink);background:var(--surface-2);border-bottom:1px solid var(--line-2);user-select:none;list-style:none}
details.ro-grader>summary::-webkit-details-marker{display:none}
details.ro-grader>summary::before{content:"▸";color:var(--ink-3);font-size:10px;margin-right:6px;transition:transform .15s}
details.ro-grader[open]>summary::before{transform:rotate(90deg)}
details.ro-grader>summary code{background:var(--surface);padding:1px 5px;border-radius:var(--r-sm);color:var(--brand);font-size:11px}
.ro-stage-list{padding:8px 10px;display:flex;flex-direction:column;gap:6px}
details.ro-stage-item{border:1px solid var(--line-2);border-radius:var(--r-sm);background:var(--surface-2)}
details.ro-stage-item>summary{cursor:pointer;padding:6px 10px;font-size:11.5px;color:var(--ink-2);display:flex;flex-wrap:wrap;align-items:center;gap:10px;user-select:none;list-style:none}
details.ro-stage-item>summary::-webkit-details-marker{display:none}
details.ro-stage-item>summary::before{content:"▸";color:var(--ink-4);font-size:9px;transition:transform .15s}
details.ro-stage-item[open]>summary::before{transform:rotate(90deg)}
.ro-stage{font-weight:700;color:var(--ink);font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:11.5px}
.ro-model code{background:var(--surface);padding:1px 5px;border-radius:var(--r-sm);color:var(--brand);font-size:10.5px}
.ro-latency{color:var(--ink-3);font-size:11px;font-variant-numeric:tabular-nums;margin-left:auto}
.ro-err{margin:6px 10px;padding:6px 10px;background:var(--err-wash);border-left:2px solid var(--err);color:var(--err-ink);font-size:11.5px;border-radius:var(--r-sm)}
.ro-sec-title{padding:6px 10px 2px;font-size:11px;color:var(--ink-3);font-weight:600}
.ro-raw{margin:0 10px 8px;padding:8px 10px;background:var(--surface);border:1px solid var(--line-2);border-radius:var(--r-sm);font-size:11.5px;line-height:1.6;white-space:pre-wrap;word-break:break-word;max-height:360px;overflow:auto;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color:var(--ink)}
details.ro-prompt-fold{margin:0 10px 10px;border-top:1px solid var(--line-2);padding-top:6px}
details.ro-prompt-fold>summary{cursor:pointer;font-size:11px;color:var(--ink-3);user-select:none;list-style:none}
details.ro-prompt-fold>summary::-webkit-details-marker{display:none}
details.ro-prompt-fold>summary::before{content:"▸";color:var(--ink-4);font-size:9px;margin-right:4px;transition:transform .15s}
details.ro-prompt-fold[open]>summary::before{transform:rotate(90deg)}
.ro-prompt{margin:6px 0 0;padding:8px 10px;background:#fbfbfc;border:1px dashed var(--line);border-radius:var(--r-sm);font-size:11px;line-height:1.55;white-space:pre-wrap;word-break:break-word;max-height:420px;overflow:auto;font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;color:var(--ink-2)}
"""


def _report_js():
    return """
(function(){
  document.addEventListener('click', function(e){
    var td = e.target.closest && e.target.closest('td.expand-col');
    if(td){
      var target = document.getElementById(td.dataset.target);
      if(!target) return;
      var hidden = target.hasAttribute('hidden');
      var span = td.querySelector('.expander');
      if(hidden){ target.removeAttribute('hidden'); if(span) span.textContent='收起 ▲'; }
      else { target.setAttribute('hidden',''); if(span) span.textContent='详情 ▼'; }
    }
  });
  document.addEventListener('click', function(e){
    var el = e.target.closest && e.target.closest('.sub-v.clamp');
    if(el){ el.classList.toggle('expanded'); }
  });
  function refreshTipIndicators(){
    document.querySelectorAll('.cell-line').forEach(function(line){
      var txt = line.querySelector('.cell-txt');
      var tip = line.querySelector('.more-tip');
      if(!txt || !tip) return;
      if(txt.scrollWidth > txt.clientWidth + 1){ tip.classList.add('on'); }
      else { tip.classList.remove('on'); }
    });
  }
  window.addEventListener('load', refreshTipIndicators);
  window.addEventListener('resize', refreshTipIndicators);
  setTimeout(refreshTipIndicators, 0);
  setTimeout(refreshTipIndicators, 100);

  var tipEl = document.createElement('div');
  tipEl.className = 'floating-tip';
  document.body.appendChild(tipEl);
  var hideTimer = null;
  function showTip(trigger){
    var text = trigger.getAttribute('data-tip') || '';
    if(!text) return;
    if(hideTimer){ clearTimeout(hideTimer); hideTimer = null; }
    tipEl.textContent = text;
    tipEl.classList.add('on');
    var rect = trigger.getBoundingClientRect();
    var tipH = tipEl.offsetHeight;
    var vw = window.innerWidth, vh = window.innerHeight;
    var top = rect.bottom + 6;
    var right = vw - rect.right;
    if(top + tipH > vh - 8){ top = Math.max(8, rect.top - tipH - 6); }
    if(right < 8){ right = 8; }
    tipEl.style.top = top + 'px';
    tipEl.style.right = right + 'px';
    tipEl.style.left = 'auto';
  }
  function scheduleHide(){
    if(hideTimer) clearTimeout(hideTimer);
    hideTimer = setTimeout(function(){ tipEl.classList.remove('on'); }, 200);
  }
  document.addEventListener('mouseenter', function(e){
    var t = e.target;
    if(t && t.classList && t.classList.contains('more-tip')){ showTip(t); }
  }, true);
  document.addEventListener('mouseleave', function(e){
    var t = e.target;
    if(t && t.classList && t.classList.contains('more-tip')){ scheduleHide(); }
  }, true);
  tipEl.addEventListener('mouseenter', function(){
    if(hideTimer){ clearTimeout(hideTimer); hideTimer = null; }
  });
  tipEl.addEventListener('mouseleave', scheduleHide);

  // ── 问号 tooltip portal ──────────────────────────────────────────────
  // .mtip 原为 .mhelp 内 position:absolute，会被祖先 overflow（.tbl-wrap
  // 横向滚动容器等）裁剪、被后续行的背景盖住。hover 时把 .mtip 搬进 body 级
  // fixed 容器，按图标矩形重新定位（贴底自动上翻），离开时搬回原位。
  var mtipPortal = document.createElement('div');
  mtipPortal.id = 'mtip-portal';
  document.body.appendChild(mtipPortal);
  var mtipCur = null;
  function mtipShow(h){
    var tip = h.querySelector('.mtip');
    if(!tip) return;
    mtipCur = h; tip._home = h;
    mtipPortal.appendChild(tip);
    mtipPortal.classList.remove('above');
    var r = h.getBoundingClientRect();
    var tw = tip.offsetWidth, th = tip.offsetHeight;
    var vw = window.innerWidth, vh = window.innerHeight;
    var left = Math.round(Math.max(8, Math.min(r.left + r.width/2 - tw/2, vw - tw - 8)));
    var top = r.bottom + 8;
    if(top + th > vh - 8){ top = Math.max(8, r.top - th - 8); mtipPortal.classList.add('above'); }
    mtipPortal.style.left = left + 'px';
    mtipPortal.style.top = top + 'px';
  }
  function mtipHide(){
    if(!mtipCur) return;
    var tip = mtipPortal.querySelector('.mtip');
    if(tip && tip._home) tip._home.appendChild(tip);
    mtipCur = null;
  }
  document.addEventListener('mouseover', function(e){
    var h = e.target.closest ? e.target.closest('.mhelp') : null;
    if(h){ if(mtipCur !== h) mtipShow(h); }
    else if(mtipCur){ mtipHide(); }
  });
  document.addEventListener('mouseout', function(e){
    if(!mtipCur) return;
    var h = e.target.closest ? e.target.closest('.mhelp') : null;
    if(h === mtipCur && !(e.relatedTarget && h.contains(e.relatedTarget))) mtipHide();
  });
  document.addEventListener('focusin', function(e){
    var h = e.target.closest ? e.target.closest('.mhelp') : null;
    if(h && mtipCur !== h) mtipShow(h);
  });
  document.addEventListener('focusout', function(e){
    var h = e.target.closest ? e.target.closest('.mhelp') : null;
    if(h === mtipCur) mtipHide();
  });
  window.addEventListener('scroll', mtipHide, true);
  window.addEventListener('resize', mtipHide);

  var inp = document.getElementById('searchInp');
  var lfToggle = document.getElementById('lfToggle');
  var lfMenu = document.getElementById('lfMenu');
  var lfSummary = document.getElementById('lfSummary');
  var LABEL_ZH_SHORT = {
    pass:'通过', acceptable:'待优化', reject:'不可接受',
    grader_failed:'判定失败', invalid:'无效', error:'异常', unparsed:'未解析'
  };
  function selectedLabels(){
    if(!lfMenu) return null;
    var set = {};
    lfMenu.querySelectorAll('input[type=checkbox]').forEach(function(cb){
      if(cb.checked) set[cb.value] = true;
    });
    return set;
  }
  function updateLfSummary(){
    if(!lfSummary || !lfMenu) return;
    var cbs = lfMenu.querySelectorAll('input[type=checkbox]');
    var total = cbs.length, checked = 0, picked = [];
    cbs.forEach(function(cb){ if(cb.checked){ checked++; picked.push(LABEL_ZH_SHORT[cb.value] || cb.value); } });
    if(checked === 0){ lfSummary.textContent = '未选'; lfToggle.classList.add('on'); }
    else if(checked === total){ lfSummary.textContent = '全部结果'; lfToggle.classList.remove('on'); }
    else if(checked <= 2){ lfSummary.textContent = picked.join(' / '); lfToggle.classList.add('on'); }
    else { lfSummary.textContent = '已选 ' + checked + ' 类'; lfToggle.classList.add('on'); }
  }
  function applyFilters(){
    var q = (inp && inp.value || '').trim().toLowerCase();
    var lbSet = selectedLabels();
    document.querySelectorAll('table.snap tbody tr').forEach(function(tr){
      if(tr.classList.contains('detail-row')) return;
      var text = tr.dataset.search || '';
      var label = tr.dataset.label || '';
      var okSearch = !q || text.indexOf(q) >= 0;
      var okLabel = !lbSet || lbSet[label];
      var show = okSearch && okLabel;
      tr.style.display = show ? '' : 'none';
      var det = tr.nextElementSibling;
      if(det && det.classList.contains('detail-row')){
        det.style.display = show ? det.style.display : 'none';
      }
    });
    setTimeout(refreshTipIndicators, 0);
  }
  if(inp){ inp.addEventListener('input', applyFilters); }
  if(lfToggle){
    lfToggle.addEventListener('click', function(e){
      e.stopPropagation();
      if(lfMenu.hasAttribute('hidden')){ lfMenu.removeAttribute('hidden'); }
      else { lfMenu.setAttribute('hidden',''); }
    });
    lfMenu.addEventListener('click', function(e){ e.stopPropagation(); });
    document.addEventListener('click', function(){ if(lfMenu) lfMenu.setAttribute('hidden',''); });
    lfMenu.querySelectorAll('input[type=checkbox]').forEach(function(cb){
      cb.addEventListener('change', function(){ updateLfSummary(); applyFilters(); });
    });
    lfMenu.querySelectorAll('.lf-act').forEach(function(btn){
      btn.addEventListener('click', function(){
        var act = btn.dataset.lfAct;
        var check = act === 'all';
        lfMenu.querySelectorAll('input[type=checkbox]').forEach(function(cb){ cb.checked = check; });
        updateLfSummary(); applyFilters();
      });
    });
    updateLfSummary();
  }

  var exportBtn = document.getElementById('exportBtn');
  function csvEscape(v){
    if(v === null || v === undefined) return '';
    var s = String(v);
    if(/[",\\n\\r]/.test(s)){ s = '"' + s.replace(/"/g,'""') + '"'; }
    return s;
  }
  // 报告体积可能 >200MB, 浏览器端拼 CSV 字符串 + Blob + createObjectURL 会失败。
  // 若 Python 侧已把 CSV 传 OSS, 优先用服务端 URL 触发浏览器原生下载。
  function downloadFromServer(url, filename){
    var a = document.createElement('a');
    a.href = url;
    a.download = filename;
    a.target = '_blank';
    a.rel = 'noopener';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
  }
  function currentFilterPredicate(){
    var q = (inp && inp.value || '').trim().toLowerCase();
    var lbSet = selectedLabels();
    return function(row){
      var label = row.label || '';
      var text = [
        row.resultId, row.traceId, row.groupId, row.category, row.user, row.query,
        row.reason, label, row.aggregate_confidence, row.humanCorrectness
      ].join(' ').toLowerCase();
      var okSearch = !q || text.indexOf(q) >= 0;
      var okLabel = !lbSet || lbSet[label];
      return okSearch && okLabel;
    };
  }
  function exportCsv(){
    var data = window.__snapshotData || [];
    var pred = currentFilterPredicate();
    var visible = data.filter(pred);
    if(visible.length === 0){ alert('当前筛选下无数据可导出'); return; }
    var ts = new Date().toISOString().replace(/[:.]/g,'-').slice(0,19);
    // 无筛选时直接走 OSS 链接(报告>200MB 时浏览器拼 CSV 会 OOM/失败)
    var urls = window.__csvUrls || {};
    var isFullExport = (visible.length === data.length);
    if(isFullExport && urls.snapshot){
      downloadFromServer(urls.snapshot, 'kb-snapshot-' + ts + '.csv');
      return;
    }
    var headers = [
      '#','resultId','traceId','groupId','category','user','query',
      'intent_flag','intent_confidence','intent_reason',
      'answer','label','overall',
      'aggregate_confidence','faithfulness','intent_match','answer_completeness',
      'link_validity','structure_ux','human_overall','human_correctness','reason',
      'prompt_version','pass_threshold','score_policy','supported_rate','strict_unsupported_count'
    ];
    var keys = [
      'caseIndex','resultId','traceId','groupId','category','user','query',
      'intent_flag','intent_confidence','intent_reason',
      'answer','label','overall',
      'aggregate_confidence','faithfulness_score','intent_match_score','answer_completeness_score',
      'link_validity_score','structure_ux_score','humanOverall','humanCorrectness','reason',
      'prompt_version','pass_threshold','score_policy','supported_rate','strict_unsupported_count'
    ];
    var lines = [headers.map(csvEscape).join(',')];
    visible.forEach(function(r){
      lines.push(keys.map(function(k){ return csvEscape(r[k]); }).join(','));
    });
    var csv = '\\ufeff' + lines.join('\\r\\n');
    var blob = new Blob([csv], {type:'text/csv;charset=utf-8'});
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url;
    a.download = 'kb-snapshot-' + ts + '.csv';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function(){ URL.revokeObjectURL(url); }, 1000);
  }
  if(exportBtn){ exportBtn.addEventListener('click', exportCsv); }

  var exportDetailBtn = document.getElementById('exportDetailBtn');
  function fmtSim(v){
    if(v === null || v === undefined || v === '') return '';
    var n = Number(v);
    if(isNaN(n)) return '';
    return n.toFixed(3);
  }
  function exportDetailCsv(){
    // 按 claim 逐行拆开的详情表 —— 每条 case 若有 N 个 claim, 就展开 N 行, query 会重复。
    // 字段与 faithfulness 逐 claim 明细表对齐: id / claim 文本 / 分类 / 严格性 / label /
    // evidence_doc / sim / evidence 原文 (LLM 抓取的支持片段 + 命中 chunk 全文)。
    // 无 claim 的 case 用一行占位, 便于追溯 case 全集。
    var data = window.__snapshotData || [];
    var pred = currentFilterPredicate();
    var visible = data.filter(pred);
    if(visible.length === 0){ alert('当前筛选下无数据可导出'); return; }
    var ts = new Date().toISOString().replace(/[:.]/g,'-').slice(0,19);
    var urls = window.__csvUrls || {};
    var isFullExport = (visible.length === data.length);
    if(isFullExport && urls.detail){
      downloadFromServer(urls.detail, 'kb-detail-' + ts + '.csv');
      return;
    }
    var headers = [
      'resultId','traceId','groupId','user','query',
      'intent_flag','intent_confidence','intent_reason',
      'query意图分类','answer',
      'claim_id','claim文本','分类','严格性','label','evidence_doc','sim',
      'LLM抓取的支持片段','命中chunk标题','命中chunk全文',
      'prompt_version','pass_threshold','score_policy','supported_rate','strict_unsupported_count',
      'overall','faithfulness','human_overall'
    ];
    var lines = [headers.map(csvEscape).join(',')];
    visible.forEach(function(r){
      var claims = Array.isArray(r.claims) ? r.claims : [];
      var auditFields = [
        r.prompt_version, r.pass_threshold, r.score_policy, r.supported_rate, r.strict_unsupported_count,
        r.overall, r.faithfulness_score, r.humanOverall
      ];
      if(claims.length === 0){
        lines.push([
          r.resultId, r.traceId, r.groupId, r.user, r.query,
          r.intent_flag, r.intent_confidence, r.intent_reason,
          r.category, r.answer,
          '','','','','','','','','',''
        ].concat(auditFields).map(csvEscape).join(','));
      } else {
        claims.forEach(function(cl){
          var strictVal = cl ? cl.strict : null;
          if(strictVal === null || strictVal === undefined){
            strictVal = ((cl && cl.category) === '规则' || (cl && cl.category) === '系统操作');
          }
          lines.push([
            r.resultId, r.traceId, r.groupId, r.user, r.query,
            r.intent_flag, r.intent_confidence, r.intent_reason,
            r.category, r.answer,
            (cl && cl.id) || '',
            (cl && cl.text) || '',
            (cl && cl.category) || '',
            strictVal ? '严格' : '宽松',
            (cl && cl.label) || '',
            (cl && cl.evidence_doc_id) || '',
            fmtSim(cl && cl.evidence_sim),
            (cl && cl.evidence_span) || '',
            (cl && cl.evidence_doc_title) || '',
            (cl && cl.evidence_doc_content) || ''
          ].concat(auditFields).map(csvEscape).join(','));
        });
      }
    });
    var csv = '\\ufeff' + lines.join('\\r\\n');
    var blob = new Blob([csv], {type:'text/csv;charset=utf-8'});
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url;
    a.download = 'kb-detail-' + ts + '.csv';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function(){ URL.revokeObjectURL(url); }, 1000);
  }
  if(exportDetailBtn){ exportDetailBtn.addEventListener('click', exportDetailCsv); }

  var metaExportBtn = document.getElementById('metaExportBtn');
  function exportMetaDisagreement(){
    var data = window.__snapshotData || [];
    var visible = data.filter(function(r){
      function validScore(v) {
        return (typeof v === 'number' || typeof v === 'string') &&
          String(v).trim() !== '' && [-1,0,1].indexOf(Number(v)) >= 0;
      }
      return validScore(r.humanOverall) && validScore(r.overall)
        && Number(r.humanOverall) !== Number(r.overall);
    });
    if(visible.length === 0){ alert('judge overall 与 human_overall 全部一致'); return; }
    var ts = new Date().toISOString().replace(/[:.]/g,'-').slice(0,19);
    var urls = window.__csvUrls || {};
    if(urls.meta_disagreement){
      downloadFromServer(urls.meta_disagreement, 'kb-meta-disagreement-' + ts + '.csv');
      return;
    }
    var headers = [
      '#','resultId','traceId','category','user','query',
      'intent_flag','intent_confidence','intent_reason',
      'answer','label','overall','human_overall',
      'faithfulness','intent_match','answer_completeness','link_validity','structure_ux',
      'aggregate_confidence','human_correctness','reason',
      'prompt_version','pass_threshold','score_policy','supported_rate','strict_unsupported_count'
    ];
    var keys = [
      'caseIndex','resultId','traceId','category','user','query',
      'intent_flag','intent_confidence','intent_reason',
      'answer','label','overall','humanOverall',
      'faithfulness_score','intent_match_score','answer_completeness_score',
      'link_validity_score','structure_ux_score',
      'aggregate_confidence','humanCorrectness','reason',
      'prompt_version','pass_threshold','score_policy','supported_rate','strict_unsupported_count'
    ];
    var lines = [headers.map(csvEscape).join(',')];
    visible.forEach(function(r){
      lines.push(keys.map(function(k){ return csvEscape(r[k]); }).join(','));
    });
    var csv = '\\ufeff' + lines.join('\\r\\n');
    var blob = new Blob([csv], {type:'text/csv;charset=utf-8'});
    var url = URL.createObjectURL(blob);
    var a = document.createElement('a');
    a.href = url;
    a.download = 'kb-meta-disagreement-' + ts + '.csv';
    document.body.appendChild(a);
    a.click();
    document.body.removeChild(a);
    setTimeout(function(){ URL.revokeObjectURL(url); }, 1000);
  }
  if(metaExportBtn){ metaExportBtn.addEventListener('click', exportMetaDisagreement); }
})();
"""


# ============================================================================
# 本地干跑（sanity check）—— 平台调用时不会走这里
# ============================================================================

if __name__ == "__main__":
    _MODEL = "mock-model"
    _GRADER_MODELS_ALL = {g: _MODEL for g in ALL_GRADERS}

    def _mk_per_grader(faith=1, intent=1, comp=1, link=1, sux=1,
                      ctx_rel_docs=None, ctx_consist="一致",
                      supported_rate=1.0, unsupported_rate=0.0, partial_rate=0.0,
                      mean_sim=0.85, single_doc=False, claims=None,
                      coverage_rate=None, coverage=None, query_type=None,
                      required_groups=None, missing_groups=None,
                      valid_rate=1.0, structure_dim=None,
                      link_label=None, link_urls=None, link_reason=None):
        """快速造 per_grader payload（对齐 kb-grader.py 输出结构）。"""

        def _fake_raw(stage, model=_MODEL, ms=1200, raw='{"label":"faithful","reason":"mock"}',
                      prompt="【AI 回答】\n（mock prompt）"):
            return [{"stage": stage, "model": model, "latency_ms": ms,
                     "raw": raw, "prompt": prompt}]

        # v2 分组选答默认结构：基础概念和规则介绍 → 必答1；系统操作 → 必答1+必答2
        _qt = query_type or "基础概念和规则介绍"
        if required_groups is None:
            required_groups = [
                {"group": "必答1", "options": ["1.1", "1.2", "1.3", "2.1", "2.2", "2.3"],
                 "satisfied": comp == 1 or _qt != "基础概念和规则介绍"},
            ]
            if _qt == "系统操作":
                required_groups.append(
                    {"group": "必答2", "options": ["3.1", "3.2"], "satisfied": comp == 1})
        if missing_groups is None:
            missing_groups = [] if comp == 1 else [
                f"{g['group']}({'/'.join(g['options'])})"
                for g in required_groups if not g.get("satisfied")
            ]
        if coverage_rate is None:
            _sat = sum(1 for g in required_groups if g.get("satisfied"))
            coverage_rate = _sat / len(required_groups) if required_groups else 1.0

        return {
            "faithfulness": {
                "score": faith, "label": "faithful" if faith == 1 else ("partial" if faith == 0 else "unfaithful"),
                "confidence": "high" if faith == 1 and mean_sim >= 0.8 else "mid",
                "reasoning": f"claims 支持率 {supported_rate:.0%} · mean sim {mean_sim:.3f}",
                "supported_rate": supported_rate, "unsupported_rate": unsupported_rate,
                "partial_rate": partial_rate, "mean_evidence_sim": mean_sim,
                "single_doc_evidence": single_doc,
                "meta": {"model_version": _MODEL, "latency_ms": 3200,
                         "prompt_version": "kb-grader-v25-context-faithfulness35",
                         "pass_threshold": 0.35, "score_policy": "support_rate_first"},
                "claims": claims or [],
                "raw_outputs": (
                    _fake_raw("split_claims", raw='{"claims":[{"id":"c1","text":"..."}]}',
                              prompt="把 AI 回答切成互不重叠的原子事实陈述...")
                    + [{"stage": f"entail:{cl.get('id','c?')}", "model": _MODEL, "latency_ms": 900,
                        "raw": '{"label":"' + str(cl.get('label') or '支持')
                               + '","evidence_doc_id":"' + str(cl.get('evidence_doc_id') or 'doc_0')
                               + '","evidence_span":"...","reason":"mock"}',
                        "prompt": "判断 claim 是否被召回上下文支持..."}
                       for cl in (claims or [])]
                ),
            },
            "intent_match": {
                "score": intent, "label": "完全回答" if intent == 1 else ("部分回答" if intent == 0 else "未回答"),
                "confidence": "mid",
                "reasoning": "答案直接针对用户问题" if intent == 1 else "答非所问",
                "meta": {"model_version": _MODEL, "latency_ms": 1100},
                "raw_outputs": _fake_raw("intent_match",
                                         raw='{"query_type":"问句","label":"完全回答","reason":"mock"}',
                                         prompt="判断答案是否直接回答了用户问的那件事..."),
            },
            "answer_completeness": {
                "score": comp,
                "label": "complete" if comp == 1 else "missing_required",
                "confidence": "mid",
                "reasoning": (
                    f"query类型={_qt}；必答组 {len(required_groups)} 组，"
                    f"已满足 {len(required_groups) - len(missing_groups)} 组"
                    + (f"，未满足：{'、'.join(missing_groups)}（组内需至少覆盖一项）" if missing_groups else "，必答组全部满足")
                    + f"；必答组满足率={coverage_rate:.2f}"
                ),
                "query_type": _qt,
                "required_groups": required_groups,
                "missing_groups": missing_groups,
                "coverage_rate": coverage_rate,
                "evidence": coverage or [],
                "meta": {"model_version": _MODEL, "latency_ms": 1800},
                "raw_outputs": _fake_raw(
                    "kb_coverage",
                    raw='{"query_type":"...","coverage":[{"id":"1.1","label":"覆盖","reason":"mock"}]}',
                    prompt="按范围归类清单判断 AI 回答对各子类型的覆盖情况..."),
            },
            "link_validity": {
                "score": link,
                "label": link_label or ("default_valid" if link == 1 else "partial_invalid"),
                "confidence": "high" if link == 1 else "mid",
                "reasoning": link_reason or "v2 标准：链接默认有效，不校验可达性",
                "valid_rate": valid_rate,
                "urls": link_urls if link_urls is not None else [
                    {"url": u, "valid": None, "note": "未验证(默认有效)"}
                    for u in []
                ],
                "has_validation": link_urls is not None,
                "meta": {"model_version": None, "latency_ms": 1},
            },
            "structure_ux": {
                "score": sux, "label": "good" if sux == 1 else ("acceptable" if sux == 0 else "poor"),
                "confidence": "mid",
                "reasoning": "结构清晰、无冗余",
                "raw_score": 3.8 if sux == 1 else (2.5 if sux == 0 else 1.2),
                "per_dim": structure_dim or {"结构清晰": 1, "无冗余": 1, "术语一致": 1, "长度适中": 1},
                "meta": {"model_version": _MODEL, "latency_ms": 900},
                "raw_outputs": _fake_raw("structure_ux",
                                         raw='{"score":3,"per_dim":{...},"reason":"mock"}',
                                         prompt="从表达体验角度给 AI 回答打分..."),
            },
            "context_relevance": {
                "score": None, "label": "diagnostic", "confidence": "high",
                "reasoning": "召回逐篇判定",
                "per_doc_labels": ctx_rel_docs or [
                    {"doc_id": "doc_0", "label": "相关", "rank": 1},
                    {"doc_id": "doc_1", "label": "边缘", "rank": 2},
                    {"doc_id": "doc_2", "label": "不相关", "rank": 3},
                ],
                "meta": {"model_version": _MODEL, "latency_ms": 2400},
                "raw_outputs": [
                    {"stage": f"relevance:{d['doc_id']}", "model": _MODEL, "latency_ms": 800,
                     "raw": '{"label":"' + str(d.get('label') or '相关') + '","reason":"mock"}',
                     "prompt": "判断本篇召回文档是否与用户问题相关..."}
                    for d in (ctx_rel_docs or [
                        {"doc_id": "doc_0", "label": "相关", "rank": 1},
                        {"doc_id": "doc_1", "label": "边缘", "rank": 2},
                        {"doc_id": "doc_2", "label": "不相关", "rank": 3},
                    ])
                ],
            },
            "context_consistency": {
                "score": 1 if ctx_consist == "一致" else (0 if ctx_consist == "部分矛盾" else -1),
                "label": ctx_consist, "confidence": "high",
                "reasoning": f"召回多篇之间 {ctx_consist}",
                "evidence": [],
                "meta": {"model_version": _MODEL, "latency_ms": 1500},
                "raw_outputs": _fake_raw("context_consistency",
                                         raw='{"label":"' + ctx_consist + '","evidence":[],"reason":"mock"}',
                                         prompt="就用户问题判断召回文档之间是否存在互相矛盾..."),
            },
        }

    def _mk_case(rid, overall, label, per_grader, query, answer,
                 human_overall=None, human_correctness="",
                 trace_id="", group_id="", user="", category="",
                 aggregate_confidence="high", eval_mode="normal",
                 retrieved_context=None):
        per_doc_labels = (per_grader.get("context_relevance") or {}).get("per_doc_labels", [])
        faith_claims = [
            {"id": cl.get("id"), "label": cl.get("label"), "evidence_doc_id": cl.get("evidence_doc_id")}
            for cl in (per_grader.get("faithfulness") or {}).get("claims", [])
        ]
        reason_parts = [
            f"{g}[{per_grader[g].get('confidence','')}]={per_grader[g].get('score')}({per_grader[g].get('label','')})"
            for g in per_grader
        ]
        score_val = {1: 1.0, 0: 0.0, -1: -1.0}.get(overall, None)
        result = {
            "resultId": rid,
            "extra": {"category": category} if category else {},
            "evaluatorResult": {"eval": {"result": {
                "success": overall == 1, "score": score_val, "label": label,
                "overall": overall,
                "aggregate_confidence": aggregate_confidence,
                "confidence": {"high": 1.0, "mid": 0.6667, "low": 0.3333}.get(aggregate_confidence, 0.0),
                "reason": " | ".join(reason_parts),
                "per_grader": per_grader,
                "per_doc_labels": per_doc_labels,
                "faithfulness_claims": faith_claims,
                "retrieved_context": retrieved_context or [],
                "grader_models": _GRADER_MODELS_ALL,
                "Q": query, "A": answer,
                "trace_id": trace_id, "group_id": group_id, "user": user,
                "human_correctness": human_correctness,
                "eval_mode": eval_mode,
            }}},
        }
        if human_overall is not None:
            result["evaluatorResult"]["eval"]["result"]["human_overall"] = human_overall
            result["evaluatorResult"]["eval"]["result"]["overall_matches_human"] = (overall == human_overall)
        return result

    # 6 条覆盖：pass / faithfulness=-1（含孤证）/ intent=-1 / completeness=-1 / link=-1 / grader_failed
    mock = [
        # 1) 全通过：所有 grader=1，faithfulness 高相似度 + 有 evidence 的 claim
        _mk_case(
            rid=2001, overall=1, label="pass",
            per_grader=_mk_per_grader(
                supported_rate=0.9, unsupported_rate=0.0, mean_sim=0.87,
                claims=[
                    {"id": "c1", "text": "商家主图视频审核时长通常为 24 小时。", "label": "支持",
                     "category": "规则", "strict": True,
                     "evidence_doc_id": "doc_0", "evidence_sim": 0.89,
                     "evidence_span": "主图视频审核时长通常为 24 小时。",
                     "evidence_doc_content": "POP 商家主图视频审核时长通常为 24 小时。工作日 9-18 点提交进入优先队列，特殊类目（酒类、医疗器械等）审核时长为 48 小时。",
                     "evidence_doc_title": "主图视频审核规则"},
                    {"id": "c2", "text": "特殊类目视频需 48 小时。", "label": "支持",
                     "category": "规则", "strict": True,
                     "evidence_doc_id": "doc_1", "evidence_sim": 0.82,
                     "evidence_span": "特殊类目（酒类、医疗器械等）审核时长为 48 小时。",
                     "evidence_doc_content": "特殊类目商品主图/视频受多部门联审影响，审核时长通常为 48 小时；含临床、金融类目审核最长 72 小时。",
                     "evidence_doc_title": "特殊类目审核时效"},
                ],
                query_type="基础概念和规则介绍",
                coverage_rate=1.0,
                coverage=[
                    {"id": "1.1", "label": "覆盖", "reason": "给出审核时长的明确定义"},
                    {"id": "1.2", "label": "覆盖", "reason": "区分了 POP/特殊类目场景"},
                    {"id": "1.3", "label": "覆盖", "reason": "说明普通类目与特殊类目时效差异"},
                    {"id": "2.1", "label": "覆盖", "reason": "明确结论：24 小时 / 48 小时"},
                    {"id": "2.2", "label": "覆盖", "reason": "引用审核规则条款"},
                    {"id": "2.3", "label": "覆盖", "reason": "提示特殊类目注意事项"},
                ],
            ),
            query="POP 商家主图视频审核时长是多少？", answer="POP 商家主图视频审核时长通常为 24 小时。特殊类目需 48 小时。",
            human_overall=1, human_correctness="正确",
            trace_id="TR-2001", group_id="grp-a", user="user-a", category="standard",
            retrieved_context=[
                {"doc_id": "doc_0", "rank": 1, "title": "主图视频审核规则",
                 "content": "POP 商家主图视频审核时长通常为 24 小时。工作日 9-18 点提交进入优先队列，特殊类目（酒类、医疗器械等）审核时长为 48 小时。",
                 "url": "https://example.invalid/demo-1"},
                {"doc_id": "doc_1", "rank": 2, "title": "特殊类目审核时效",
                 "content": "特殊类目商品主图/视频受多部门联审影响，审核时长通常为 48 小时；含临床、金融类目审核最长 72 小时。",
                 "url": ""},
            ],
        ),
        # 2) faithfulness=-1：1/3 完全支持，低于 35%，存在严格类不支持。
        _mk_case(
            rid=2002, overall=-1, label="reject",
            per_grader=_mk_per_grader(
                faith=-1, supported_rate=1/3, unsupported_rate=2/3, partial_rate=0.0,
                mean_sim=0.32, single_doc=False,
                claims=[
                    {"id": "c1", "text": "退货运费默认全额报销。", "label": "不支持",
                     "category": "规则", "strict": True,
                     "evidence_doc_id": None, "evidence_sim": None},
                    {"id": "c2", "text": "商家可自行决定运费承担方。", "label": "支持",
                     "category": "规则", "strict": True,
                     "evidence_doc_id": "doc_0", "evidence_sim": 0.71},
                    {"id": "c3", "text": "系统会自动 3 秒内退款。", "label": "不支持",
                     "category": "系统操作", "strict": True,
                     "evidence_doc_id": None, "evidence_sim": None},
                ],
            ),
            query="POP 退货运费谁承担？", answer="退货运费默认全额报销给消费者，商家可自行决定运费承担方，系统会 3 秒内自动退款。",
            human_overall=-1, human_correctness="错误",
            trace_id="TR-2002", group_id="grp-a", user="user-b", category="edge",
        ),
        # 3) intent=0：答非所问（v2：未回答/部分回答判 0 不再 -1）
        _mk_case(
            rid=2003, overall=0, label="acceptable",
            per_grader=_mk_per_grader(intent=0),
            query="调价申请要多久审批？",
            answer="调价功能位于「商品管理 → 价格中心 → 调价申请」入口，请通过该路径操作。",
            aggregate_confidence="mid",
            trace_id="TR-2003", user="user-c", category="standard",
        ),
        # 4) answer_completeness=0：必答2 未满足（系统操作，3.1/3.2 均未覆盖；v2 分组选答）
        _mk_case(
            rid=2004, overall=0, label="acceptable",
            per_grader=_mk_per_grader(
                comp=0, query_type="系统操作",
                required_groups=[
                    {"group": "必答1", "options": ["1.1", "1.2", "1.3", "2.1", "2.2", "2.3"],
                     "satisfied": True},
                    {"group": "必答2", "options": ["3.1", "3.2"], "satisfied": False},
                ],
                missing_groups=["必答2(3.1/3.2)"], coverage_rate=0.5,
                coverage=[
                    {"id": "1.1", "label": "覆盖", "reason": "解释了优惠券概念"},
                    {"id": "1.2", "label": "覆盖", "reason": "说明适用商家范围"},
                    {"id": "1.3", "label": "覆盖", "reason": "区分满减与优惠券"},
                    {"id": "2.1", "label": "覆盖", "reason": "给出可创建的结论"},
                    {"id": "2.2", "label": "覆盖", "reason": "引用营销规则条款"},
                    {"id": "2.3", "label": "覆盖", "reason": "提示面额限制注意事项"},
                    {"id": "3.1", "label": "未覆盖", "reason": "答案未给操作入口/路径"},
                    {"id": "3.2", "label": "未覆盖", "reason": "答案未提操作步骤/权限"},
                    {"id": "3.3", "label": "未覆盖", "reason": "答案未提创建后的验证结果（可答）"},
                ],
            ),
            query="如何创建、领取优惠券？生效条件是什么？",
            answer="创建优惠券路径：营销中心 → 优惠券 → 新建。",
            trace_id="TR-2004", user="user-d", category="permission",
        ),
        # 5) link_validity：带链接验证结果（1 有效 + 1 失效 → 0 分），输出链接列表卡片
        _mk_case(
            rid=2005, overall=0, label="acceptable",
            per_grader=_mk_per_grader(
                link=0, link_label="partial_invalid", valid_rate=0.5,
                link_reason="链接验证结果：1/2 条 URL 失效（有效率 50%）",
                link_urls=[
                    {"url": "https://example.invalid/demo-2", "valid": True, "note": "HTTP 200"},
                    {"url": "https://example.invalid/demo-3", "valid": False, "note": "HTTP 404"},
                ],
            ),
            query="发票开具流程文档在哪里？",
            answer="请查阅：https://example.invalid/demo-2 https://example.invalid/demo-3",
            aggregate_confidence="mid",
            trace_id="TR-2005", user="user-e", category="negative",
        ),
        # 6) grader_failed：faithfulness=null（LLM 异常）
        {
            "resultId": 2006,
            "extra": {"category": "trial"},
            "evaluatorResult": {"eval": {"result": {
                "success": False, "score": None, "label": "grader_failed",
                "overall": None,
                "aggregate_confidence": "low", "confidence": 0.3333,
                "reason": "Gate 判定失败：faithfulness",
                "per_grader": {
                    "faithfulness": {
                        "score": None, "label": "judge_failed", "confidence": "low",
                        "reasoning": "claim 切分异常：TimeoutError: LLM 网关超时",
                        "meta": {"model_version": None, "latency_ms": 180000},
                    },
                    "intent_match": {
                        "score": 1, "label": "完全回答", "confidence": "mid",
                        "reasoning": "答案直接回答", "meta": {"model_version": _MODEL, "latency_ms": 1200},
                    },
                    "link_validity": {
                        "score": 1, "label": "no_url", "confidence": "high",
                        "reasoning": "答案无 URL", "meta": {"model_version": None, "latency_ms": 5},
                    },
                    "answer_completeness": {
                        "score": 1, "label": "complete", "confidence": "mid",
                        "reasoning": "query类型=基础概念和规则介绍；必答组 1 组，已满足 1 组，必答组全部满足；必答组满足率=1.00",
                        "query_type": "基础概念和规则介绍",
                        "required_groups": [
                            {"group": "必答1", "options": ["1.1", "1.2", "1.3", "2.1", "2.2", "2.3"],
                             "satisfied": True},
                        ],
                        "missing_groups": [], "coverage_rate": 1.0, "evidence": [],
                        "meta": {"model_version": _MODEL, "latency_ms": 1400},
                    },
                    "structure_ux": {
                        "score": 1, "label": "good", "confidence": "mid",
                        "reasoning": "结构清晰",
                        "raw_score": 3.5, "per_dim": {},
                        "meta": {"model_version": _MODEL, "latency_ms": 800},
                    },
                    "context_relevance": {
                        "score": None, "label": "diagnostic", "confidence": "high",
                        "per_doc_labels": [
                            {"doc_id": "doc_0", "label": "相关", "rank": 1},
                        ],
                        "meta": {"model_version": _MODEL, "latency_ms": 900},
                    },
                    "context_consistency": {
                        "score": 1, "label": "一致", "confidence": "high",
                        "reasoning": "一致", "evidence": [],
                        "meta": {"model_version": _MODEL, "latency_ms": 700},
                    },
                },
                "per_doc_labels": [{"doc_id": "doc_0", "label": "相关", "rank": 1}],
                "faithfulness_claims": [],
                "grader_models": _GRADER_MODELS_ALL,
                "Q": "怎么开店？", "A": "开店流程：注册 → 提交资质 → 审核 → 开通。",
                "trace_id": "TR-2006", "group_id": "grp-b", "user": "user-f",
                "human_correctness": "", "eval_mode": "normal",
            }}},
        },
    ]

    # 直接运行时仅验证样例。平台调用 calculate 时仍保留原报告生成和上传流程。
    def _offline_check(report, rows):
        exports = _build_export_rows(rows)
        _build_csv_snapshot(exports)
        _build_csv_detail(exports)
        _build_csv_meta_disagreement(exports)
        _render_report_html(report, rows, export_rows=exports)
        return ""

    _platform_report = _generate_and_upload_report
    try:
        _generate_and_upload_report = _offline_check
        result = IndicatorCalculator().calculate(mock)
    finally:
        _generate_and_upload_report = _platform_report
    print("indicator_results_list count:", len(result["indicator_results_list"]))
    print("本地示例已验证报告和 CSV，未上传。")
    print("snapshot rows:", len(result["report"]["snapshot"]["rows"]))
    print("badcase_list:", result.get("badcase_list"))
    print("三值分布:", {s["key"]: s["count"] for s in result["report"]["distribution"]["segments"]})
    print("KPI:")
    for c in result["report"]["kpi_cards"]:
        print(f"  {c['label']}: {c['value']}{c.get('unit','')} ({c['footer']})")
