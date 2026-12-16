import concurrent.futures
import json
import os
import re
import threading
import time

import requests

# ============================================================================
# 知识库问答质量评估器 v2.5（公开版）
# 在运行环境中配置模型服务，参见同目录 README.md。不要将凭据写入代码。
# 每题由 EvaluatorCalculator.evaluate() 打分，配套 indicator.py 汇总整批结果。
#
# 7 个 grader（v2 评分标准，2026-10 重设计）：
#   link_validity        内容质量·Gate·Code       链接有效性（默认有效，提供验证结果时按实测判分）
#   intent_match         生成质量·Gate·ScoreModel  答非所问（v2：未回答/部分回答 → 0，不再 -1）
#   answer_completeness  生成质量·Gate·ScoreModel  必答组覆盖（v2：先判 query 类型，再按
#                                                 分组选答检查，任一必答组未满足 → 0）
#   faithfulness         生成质量·Gate·claim蕴含   忠实度（v2.5 支持率达标优先）
#   structure_ux         生成质量·Score·ScoreModel 表达体验（v2：最低 0，不再 -1）
#   context_relevance    检索性能·诊断·LabelModel  召回逐篇相关性
#   context_consistency  内容质量·诊断·LabelModel  召回多篇矛盾
#
# v2.5 保留新版 context 归一化和合并判定，恢复 35% 达标优先。
#   完全支持条数 / 全部断言条数 >= FAITHFULNESS_PASS_THRESHOLD 时得 1。
#   未达标且存在严格类不支持得 -1，其余得 0。部分支持不折算。
#   断言的原始严格性与证据仍然保留，供报告逐条核查。
#   数据集传入链接验证结果（link_validation_result）时：link_validity 按结果评分
#   （部分失效→0，全部失效→-1），faithfulness 注入验证上下文，操作路径严格比对。
#
# per-case 合成（v2）：
#   任一 Gate=null → overall=null（grader_failed，进人工）
#   任一 Gate=-1   → overall=-1  （忠实度未达标且有严格类不支持，或链接全失效）
#   任一 Gate=0    → overall=0   （含支持率不足、未包含必答点、链接部分失效等情形）
#   表达体验为 0 或判定失败 → overall=0，其他情况通过
#   诊断项不参与 overall，只喂指标层。
#
# executionMode = CODE_GRADER（mode10），平台按数据集逐条调用
#   EvaluatorCalculator().evaluate(data_item)
#
# 【数据集字段】（与 router-grader 兼容）
#   Q                  ：用户 query（必填，缺则 invalid）
#   A                  ：AI 实际回答（必填，缺则 invalid）
#   retrieved_context  ：召回上下文 list[{doc_id, content, rank, title?, url?}]
#                        缺 doc_id → 下标补；缺 rank → 顺序补；content 空的丢弃
#                        兼容新版知识库对象 {"ccSearch": {"hierHits": [], "grepHits": []}, "kb": {"hits": []}}
#                        （可直接放在 retrieved_context / context，或 case 顶层的 ccSearch / kb）
#   trace_id/group_id/pin/user/human_correctness/human_overall ：透传，评估器不消费
#
# 【一期范围】（对齐实现设计 §6）
#   - normal/deep 合并判定意图、完整性、表达和召回一致性。忠实度单独切分断言和判定支持度。
#   - 批量归并（性能优化，2026-09-29）：
#       faithfulness 的 claim 蕴含 / context_relevance 的召回逐篇，默认**合并成各 1 次调用**，
#       失败或漏判时回退逐条（结果与逐条口径一致，见函数内 batch_mode）。
#       动因：LLM_MIN_INTERVAL_MS 是共享 client 上的**进程级**发车间隔，逐条调用会被串行化。
#   - 主观三项（intent/completeness/structure）置信度固定 mid，不自报不采样
#   - faithfulness 置信度 = min(蕴含比例档, evidence 相似度档)（两维木桶）
#   - 不做：Gate 短路/诊断抽样/k 次采样/embedding 双通道/模型分层（均二期）
# ============================================================================


# ============================================================================
# LLM 网关配置 —— 模型限流降级链
# ============================================================================

LLM_BASE_URL = os.getenv("KB_LLM_BASE_URL", "").strip().rstrip("/")
LLM_API_KEY = os.getenv("KB_LLM_API_KEY", "").strip()
JUDGE_MODELS = [v.strip() for v in os.getenv("KB_JUDGE_MODELS", "").split(",") if v.strip()]
DEFAULT_TRIGGER = os.getenv("KB_TRIGGER_ID", "").strip()
TRIGGER_HEADER = os.getenv("KB_TRIGGER_HEADER", "").strip()


def _model_headers(api_key, trigger):
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"
    if trigger and TRIGGER_HEADER and TRIGGER_HEADER.lower() not in {
        "authorization", "content-type", "host", "cookie", "proxy-authorization"
    }:
        headers[TRIGGER_HEADER] = trigger
    return headers


LLM_TIMEOUT = 180
LLM_MAX_RETRIES_PER_MODEL = 2
LLM_RETRY_DELAY_MS = 3000
# 发车间隔（ms）—— 挂在**共享** client 上（ModelGatewayClient._last_request_ts + 锁），
# 所以它是**进程级**的串行上限：全局吞吐 = 1000 / 本值 次每秒，与 LLM_MAX_WORKERS 无关。
# 原值 1000 把并发压成全局 1 QPS，LLM_MAX_WORKERS=4 事实上失效，是单 case 耗时主瓶颈。
# 现值 250 对齐 LLM_MAX_WORKERS=4 → 理论 4 QPS。网关实测 QPS 更低时用环境变量回调，
# 不需要改代码：KB_LLM_MIN_INTERVAL_MS=500（收紧）/ =0（不节流，仅靠 workers 限并发）。
# 空串/非法值一律回落到默认，避免部署时给了个空变量把模块导入搞崩。
_LLM_MIN_INTERVAL_RAW = (os.environ.get("KB_LLM_MIN_INTERVAL_MS") or "").strip()
try:
    LLM_MIN_INTERVAL_MS = int(_LLM_MIN_INTERVAL_RAW) if _LLM_MIN_INTERVAL_RAW else 250
except ValueError:
    LLM_MIN_INTERVAL_MS = 250
JUDGE_TEMPERATURE = 0.0


# ============================================================================
# Embedding 配置 —— faithfulness 两维木桶的 evidence 相似度维
# ----------------------------------------------------------------------------
# 相似度 = 余弦(embedding(claim.text), embedding(evidence 召回篇 content))。
# 可选。使用 /v1/embeddings。向量服务不自动继承主服务的密钥或访问地址。
# 不配置则跳过相似度计算，不影响支持率的判定。
EMBEDDING_BASE_URL = os.getenv("KB_EMBEDDING_BASE_URL", "").strip().rstrip("/")
EMBEDDING_API_KEY = os.getenv("KB_EMBEDDING_API_KEY", "").strip()
EMBEDDING_MODEL = os.getenv("KB_EMBEDDING_MODEL", "").strip()
EMBEDDING_TIMEOUT = 30
EMBEDDING_MAX_RETRIES = 2


# ============================================================================
# 阈值常量 —— 校准起点，非最终值（校准 loop 用真实数据调，实现设计 §7）
# ============================================================================

# faithfulness evidence 相似度分 → 档
SIM_HIGH = 0.8
SIM_LOW = 0.5

# 与 SIM_HIGH / SIM_LOW 及 _rate_bucket 的置信度分档独立。
FAITHFULNESS_PASS_THRESHOLD = 0.35
FAITHFULNESS_SCORE_POLICY = "support_rate_first"

# v2：链接默认有效，不再做可达性探测（原 LINK_TIMEOUT/LINK_MAX_WORKERS 已移除）

# 单条 case 内 LLM 调用并发上限：faithfulness 逐 claim、context_relevance 逐篇共用。
# 不宜过高——并发瞬时打到 LLM 网关，过高触发网关 QPS 限流，降级重试反而更慢；
# 过低压不住 §7 的串行 180s 超时墙。4 是保守起点，按网关实测 QPS 调。
# 注意：本值只限制「同时在飞」的请求数，实际 QPS 还受 LLM_MIN_INTERVAL_MS 双重约束；
# 两者要一起看 —— 期望吞吐 = min(MAX_WORKERS, 1000 / MIN_INTERVAL_MS) 次每秒。
LLM_MAX_WORKERS = 4

# eval_mode → 跑哪些 grader
GATE_GRADERS = ["faithfulness", "intent_match", "answer_completeness", "link_validity"]
SCORE_GRADERS = ["structure_ux"]
DIAGNOSTIC_GRADERS = ["context_relevance", "context_consistency"]

EVAL_MODE_GRADERS = {
    "smoke": GATE_GRADERS,                                        # 仅 4 Gate
    "normal": GATE_GRADERS + SCORE_GRADERS + DIAGNOSTIC_GRADERS,  # 7 全跑
    "deep": GATE_GRADERS + SCORE_GRADERS + DIAGNOSTIC_GRADERS,    # 一期 deep==normal，采样二期
}
DEFAULT_EVAL_MODE = "normal"

PROMPT_VERSION = "kb-grader-v25-context-faithfulness35"


# ============================================================================
# 复用骨架（对齐 router-grader）：JSON 解析 / 置信度归一化 / 占位符渲染 / 木桶
# ============================================================================

def parse_json_output(raw, flat_keys=None):
    text = raw.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.lower().startswith("json"):
            text = text[4:].strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError(f"无法从 LLM 输出解析 JSON: {raw[:200]}")
    try:
        return json.loads(text[start:end + 1])
    except json.JSONDecodeError:
        # 常见失败模式：模型在字符串值里复述答案原文时输出未转义引号
        # （如 reason 里写 答案给出"能调价"结论），导致整个 JSON 非法。
        # 若调用方声明了扁平字段集，则逐 key 正则抽取兜底；抽不齐才原样抛错。
        if flat_keys:
            repaired = _extract_flat_fields(text, flat_keys)
            if repaired is not None:
                return repaired
        raise


def _extract_flat_fields(text, keys):
    """json.loads 失败时的兜底：按 "key": "value" 惰性正则逐个抽取扁平字段。

    值的边界取「引号 + 其后紧跟逗号/右括号/行尾」——内层未转义引号后面
    跟的不是这些定界符，因此能跳过。仅当全部 keys 都抽到才返回 dict。
    """
    out = {}
    for k in keys:
        m = re.search(rf'"{k}"\s*:\s*"(.*?)"(?=\s*[,}}]|$)', text, re.S | re.M)
        if not m:
            return None
        out[k] = m.group(1)
    return out


def _normalize_confidence(val):
    s = str(val or "").strip().lower()
    if s in ("high", "mid", "low"):
        return s
    if s == "高":
        return "high"
    if s == "中":
        return "mid"
    if s == "低":
        return "low"
    return "mid"


CONFIDENCE_SCORE = {"high": 1.0, "mid": 0.6667, "low": 0.3333}
CONF_RANK = {"high": 3, "mid": 2, "low": 1}


def _min_confidence(conf_list):
    """木桶原理：取最低置信档。"""
    if not conf_list:
        return "low"
    lowest = min(CONF_RANK.get(c, 1) for c in conf_list)
    return {3: "high", 2: "mid", 1: "low"}[lowest]


def _render(template, mapping):
    """占位符替换（避免 str.format 被用户输入里的 {} 撑破）。"""
    out = template
    for k, v in mapping.items():
        out = out.replace(f"<<{k}>>", v)
    return out


# ============================================================================
# LLM 网关客户端（模型链降级）
# ============================================================================

class ModelGatewayClient:
    """兼容聊天补全接口的模型客户端，主模型调用失败时尝试下一模型。"""

    def __init__(self, models):
        self.base_url = LLM_BASE_URL.rstrip("/")
        self.api_key = LLM_API_KEY
        self.models = list(models)
        self.trigger_erp = DEFAULT_TRIGGER
        self._last_request_ts = 0.0
        # 并发下（faithfulness 逐 claim / context_relevance 逐篇经 _map_concurrent）
        # 多线程共用一个 client，_last_request_ts 读写需加锁防竞态。
        self._ts_lock = threading.Lock()

    def complete(self, prompt, system_prompt="", temperature=JUDGE_TEMPERATURE):
        if not self.base_url or not self.api_key or not self.models:
            raise RuntimeError("请配置 KB_LLM_BASE_URL、KB_LLM_API_KEY 和 KB_JUDGE_MODELS")
        messages = []
        if system_prompt:
            messages.append({"role": "system", "content": system_prompt})
        messages.append({"role": "user", "content": prompt})

        total = len(self.models)
        last_error = None
        for idx, model in enumerate(self.models):
            if idx > 0:
                print(f"切换到备用模型 [{idx + 1}/{total}]")
            for attempt in range(LLM_MAX_RETRIES_PER_MODEL):
                try:
                    text = self._do_complete(messages, model, temperature)
                    return text, model
                except Exception as e:
                    last_error = type(e).__name__
                    is_last_attempt = attempt == LLM_MAX_RETRIES_PER_MODEL - 1
                    if not is_last_attempt:
                        delay = LLM_RETRY_DELAY_MS * (attempt + 1) / 1000.0
                        print(f"模型调用失败（{last_error}），{delay:.0f}s 后重试")
                        time.sleep(delay)
                    else:
                        print(f"当前模型调用失败（{last_error}）")
        raise RuntimeError(f"全部 {total} 个模型均失败: {last_error}")

    def _do_complete(self, messages, model, temperature):
        # 限流节流：锁内算出本次该等多久并预占时间戳（原子），sleep 放锁外不阻塞他线程。
        # 并发下多线程错峰发车（间隔 LLM_MIN_INTERVAL_MS），而非串行阻塞——既防竞态又不废并发。
        with self._ts_lock:
            now = time.time() * 1000
            wait_ms = max(0.0, LLM_MIN_INTERVAL_MS - (now - self._last_request_ts))
            # 预占：把下一个可发车时间点推后，后到的线程基于这个新基准继续错峰
            self._last_request_ts = now + wait_ms
        if wait_ms > 0:
            time.sleep(wait_ms / 1000.0)

        body = {
            "model": model,
            "messages": messages,
            "stream": False,
            "temperature": temperature,
        }
        resp = requests.post(
            f"{self.base_url}/v1/chat/completions",
            json=body,
            headers=_model_headers(self.api_key, self.trigger_erp),
            timeout=LLM_TIMEOUT,
        )
        if resp.status_code != 200:
            raise RuntimeError(f"HTTP {resp.status_code}")

        data = resp.json()
        if isinstance(data, dict) and data.get("error"):
            raise RuntimeError("模型服务返回错误")

        choices = data.get("choices") or []
        if not choices:
            raise RuntimeError("响应缺少 choices")
        msg = choices[0].get("message") or {}
        content = msg.get("content") or msg.get("reasoning_content") or choices[0].get("text") or ""
        return str(content).strip()


# ============================================================================
# Embedding 客户端（faithfulness 相似度维）
# ----------------------------------------------------------------------------
# EMBEDDING_BASE_URL 为空 → is_configured()=False，相似度维降级为 low（不阻塞）。
# 批量 embed 一次请求多条文本；失败重试；异常返回 None（调用侧走降级）。
# ============================================================================

class EmbeddingClient:
    def __init__(self):
        self.base_url = (EMBEDDING_BASE_URL or "").rstrip("/")
        self.api_key = EMBEDDING_API_KEY
        self.model = EMBEDDING_MODEL
        self.trigger_erp = DEFAULT_TRIGGER

    def is_configured(self):
        return bool(self.base_url and self.model)

    def embed_texts(self, texts):
        """批量文本 → 向量列表。未配置/异常返回 None（调用侧降级）。"""
        if not self.is_configured():
            return None
        cleaned = [str(t or "").strip() for t in texts]
        if not any(cleaned):
            return None
        last_error = None
        for attempt in range(EMBEDDING_MAX_RETRIES):
            try:
                resp = requests.post(
                    f"{self.base_url}/v1/embeddings",
                    json={"model": self.model, "input": cleaned},
                    headers=_model_headers(self.api_key, self.trigger_erp),
                    timeout=EMBEDDING_TIMEOUT,
                )
                if resp.status_code != 200:
                    raise RuntimeError(f"HTTP {resp.status_code}")
                data = resp.json() or {}
                items = data.get("data") or []
                if len(items) != len(cleaned):
                    raise RuntimeError(f"embedding 返回条数 {len(items)} != 输入 {len(cleaned)}")
                # 按 index 排序，保证与输入顺序对齐
                items_sorted = sorted(items, key=lambda it: it.get("index", 0))
                return [it.get("embedding") or [] for it in items_sorted]
            except Exception as e:  # noqa: BLE001
                last_error = type(e).__name__
                if attempt < EMBEDDING_MAX_RETRIES - 1:
                    time.sleep(EMBEDDING_RETRY_DELAY)
        print(f"⚠️ embedding 调用失败，相似度维降级: {last_error}")
        return None


EMBEDDING_RETRY_DELAY = 2.0


def cosine_similarity(vec_a, vec_b):
    """余弦相似度。任一向量为空 → 0.0。"""
    if not vec_a or not vec_b or len(vec_a) != len(vec_b):
        return 0.0
    dot = sum(a * b for a, b in zip(vec_a, vec_b))
    norm_a = sum(a * a for a in vec_a) ** 0.5
    norm_b = sum(b * b for b in vec_b) ** 0.5
    if norm_a == 0 or norm_b == 0:
        return 0.0
    return dot / (norm_a * norm_b)


def _sim_bucket(sim):
    """相似度分 → 档。"""
    if sim >= SIM_HIGH:
        return "high"
    if sim >= SIM_LOW:
        return "mid"
    return "low"


def _rate_bucket(rate):
    """支持率的置信度分档，仅用于置信度。"""
    if rate >= 0.9:
        return "high"
    if rate >= 0.7:
        return "mid"
    return "low"


# ============================================================================
# 召回上下文归一化
# ============================================================================

# ─── 召回片段分类 (概念 / 规则 / 系统操作 / 帮助 / 其他) ────────────────────
# 用启发式规则给每个 chunk 打分类, 供下游 (报告 / 指标切片) 消费。
# 判定顺序: 系统操作 > 规则 > 帮助 > 概念 (先判特征最鲜明的), 命中数最多的类别胜出;
# 均为 0 → 其他。特征词命中 title/content 前 400 字, 命中≥1 即算。
# 一次分类, 通过 retrieved_context[i].category 返回, 报告/指标层直接读, 口径统一。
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

def _first_value(item, *keys):
    """按顺序取第一个有内容的字段，保留数值 0。"""
    for key in keys:
        value = item.get(key)
        if value is None or (isinstance(value, str) and not value.strip()):
            continue
        if isinstance(value, (list, dict)) and not value:
            continue
        return value
    return None


def _extract_url_from_text(text):
    """从工具材料的纯文本里抽取第一个 http(s) 链接。"""
    match = re.search(r"https?://[^\s)\]\"'<>]+", str(text or ""))
    return match.group(0) if match else ""


def _flatten_kb_context(raw_context):
    """把新版知识库召回对象拆成原始条目列表。

    兼容两种检索模式：
      - ccSearch：启发式搜索，含 hierHits（层级路）/ grepHits（关键词路）
      - kb：知识库召回，含 hits

    也兼容 snake_case 以及召回字段直接平铺在顶层的写法。
    返回 [(mode, item)]，mode 取 hier / grep / kb；无法识别时返回 None。
    """
    if not isinstance(raw_context, dict):
        return None
    cc_search = _first_value(
        raw_context, "ccSearch", "cc_search", "ccsearch")
    kb = raw_context.get("kb")
    if not isinstance(cc_search, dict):
        cc_search = {}
    if not isinstance(kb, dict):
        kb = {}
    hier_hits = _first_value(
        cc_search, "hierHits", "hier_hits") or _first_value(
        raw_context, "hierHits", "hier_hits")
    grep_hits = _first_value(
        cc_search, "grepHits", "grep_hits") or _first_value(
        raw_context, "grepHits", "grep_hits")
    kb_hits = _first_value(kb, "hits") or _first_value(
        raw_context, "hits", "kb_hits")
    pairs = []
    if isinstance(hier_hits, list):
        pairs.extend(("hier", item) for item in hier_hits)
    if isinstance(grep_hits, list):
        pairs.extend(("grep", item) for item in grep_hits)
    if isinstance(kb_hits, list):
        pairs.extend(("kb", item) for item in kb_hits)
    return pairs or None


def _normalize_new_kb_item(item, mode, index):
    """新版知识库单条召回 → 内部结构 {doc_id, content, rank, title, url}。"""
    if not isinstance(item, dict):
        return None
    parts = []
    if mode == "kb":
        # 知识库召回：answer 是切片正文；工具类正文在 material，link 为空时从材料里抽 URL
        content = _first_value(item, "answer", "material", "content", "text")
        doc_id = _first_value(item, "chunk_id", "file_id", "id", "folder_id", "doc_id")
        # 切片标题（如"分块1"）信息量低，优先用 references 这一文档级标题
        title = _first_value(item, "references", "title", "question_title")
        url = _first_value(item, "link", "url")
        if not url or str(url).strip() == "#":
            url = _extract_url_from_text(_first_value(item, "material") or content)
        suffix = "kb"
    else:
        if mode == "grep":
            # 关键词路：命中证据片段优先于整篇正文
            snippets = item.get("snippets")
            if isinstance(snippets, list):
                for s in snippets:
                    text = s.get("text") if isinstance(s, dict) else s
                    if isinstance(text, str) and text.strip():
                        parts.append(text.strip())
            content = "\n".join(parts) or _first_value(item, "content", "summary", "text")
            suffix = "cc-grep"
        else:
            # 层级路：整篇正文优先，摘要兜底
            content = _first_value(item, "content", "summary", "text")
            suffix = "cc-hier"
        doc_id = _first_value(item, "rule_id", "doc_id", "chunk_id", "id")
        title = _first_value(item, "title", "references")
        url = _first_value(item, "url", "link")
    content = str(content or "").strip()
    if not content:
        return None
    return {
        "doc_id": str(doc_id).strip() if doc_id is not None else f"{suffix}#{index}",
        "content": content,
        "rank": index + 1,
        "title": str(title or "").strip(),
        "url": "" if str(url or "").strip() == "#" else str(url or "").strip(),
        # 仅用于归并。片段分开比对，避免重复拼入已出现在全文中的句子。
        "_mode": mode,
        "_parts": parts,
        "_generated": doc_id is None,
    }


def _dedupe_context_docs(docs):
    """按首次命中顺序保留证据，显式 ID 优先于自动编号。

    同一 ccSearch 文档合并层级全文和互补的命中片段。
    KB 切片及旧格式条目只去掉同 ID 且正文相同的副本，同 ID 不同正文独立编号。
    """
    reserved = {doc["doc_id"] for doc in docs if not doc.get("_generated")}
    used = set()
    next_suffix = {}
    groups = {}
    for doc in docs:
        base = doc["doc_id"]
        generated = bool(doc.get("_generated"))
        is_cc = doc.get("_mode") in ("hier", "grep")
        key = (base, generated, None if is_cc else doc["content"])
        if key not in groups:
            # 加后缀时跳过后面可能出现的真实 ID，避免把证据绑定到其他切片。
            doc_id = base
            if base in used or (generated and base in reserved):
                suffix = next_suffix.get(base, 2)
                while f"{base}#{suffix}" in reserved or f"{base}#{suffix}" in used:
                    suffix += 1
                doc_id = f"{base}#{suffix}"
                next_suffix[base] = suffix + 1
            used.add(doc_id)
            groups[key] = ({"doc_id": doc_id, "rank": doc["rank"]}, [])
        current, parts = groups[key]
        for field in ("title", "url"):
            current[field] = current.get(field) or doc.get(field) or ""
        for text in doc.get("_parts") or [doc["content"]]:
            if any(text in old for old in parts):
                continue
            parts[:] = [old for old in parts if old not in text]
            parts.append(text)
    return [dict(doc, content="\n\n".join(parts)) for doc, parts in groups.values()]


def _normalize_context(raw_context):
    """归一化 retrieved_context：补 doc_id（下标）、补 rank（顺序）、丢空 content。

    入参可为：
      - list[dict]（原方案 B 契约字段：doc_id/content/rank/title/url）
      - list[str]（纯文本时 content=该串、doc_id/rank 由位置补）
      - **str**（JSON 字符串，离线数据集常用格式：整个 context 列表被序列化成一个字段）
      - list[dict]（离线扩展字段：road_name/text/score/rank/source/raw_doc.title 等，
        脚本自动映射到内部 doc_id/content/title）
      - **dict / dict 的 JSON 字符串**（新版知识库：{"ccSearch":{"hierHits":[],
        "grepHits":[]}, "kb":{"hits":[]}}，见 _flatten_kb_context）
    返回 list[{doc_id, content, rank, title, url}]。
    """
    # str → 尝试当 JSON 反序列化（离线数据集常把 context 列表 dump 成字符串）
    if isinstance(raw_context, str):
        s = raw_context.strip()
        if not s:
            return []
        try:
            raw_context = json.loads(s)
        except (json.JSONDecodeError, ValueError):
            # 不是 JSON → 当纯文本兜底，切成单条 doc
            return [{
                "doc_id": "doc_0", "content": s, "rank": 1, "title": "", "url": "",
            }]
    # 新版知识库对象：直接拆 hierHits / grepHits / kb.hits
    kb_pairs = _flatten_kb_context(raw_context)
    if kb_pairs is not None:
        docs = []
        for i, (mode, item) in enumerate(kb_pairs):
            doc = _normalize_new_kb_item(item, mode, i)
            if doc:
                docs.append(doc)
        return _dedupe_context_docs(docs)
    if not raw_context or not isinstance(raw_context, list):
        return []
    normalized = []
    for i, item in enumerate(raw_context):
        generated = True
        if isinstance(item, str):
            content = item.strip()
            doc_id, rank, title, url = f"doc_{i}", i + 1, "", ""
        elif isinstance(item, dict):
            # 新版知识库条目（context 直接是 hits 列表时）
            retrieval_type = str(item.get("retrieval_type") or "").strip().lower()
            if retrieval_type in ("hier", "grep"):
                doc = _normalize_new_kb_item(item, retrieval_type, i)
                if doc:
                    normalized.append(doc)
                continue
            if ("chunk_id" in item or "kb_type" in item or "service_key" in item
                    or (("answer" in item or "material" in item)
                        and "raw_doc" not in item)):
                doc = _normalize_new_kb_item(item, "kb", i)
                if doc:
                    normalized.append(doc)
                continue
            # 内容字段：优先 content（原契约），否则 text（离线扩展），否则空
            content = str(_first_value(item, "content", "text") or "").strip()
            # doc_id：优先 doc_id（原契约），否则 source（离线：库名如"京麦垂域QA"），否则 road_name + 下标
            raw_doc_id = _first_value(item, "doc_id")
            generated = raw_doc_id is None
            if generated:
                source = str(item.get("source") or "").strip()
                road_name = str(item.get("road_name") or "").strip()
                if source:
                    raw_doc_id = f"{source}#{i}"  # 加下标避免同库多篇 doc_id 重复
                elif road_name:
                    raw_doc_id = f"{road_name}#{i}"
                else:
                    raw_doc_id = f"doc_{i}"
            doc_id = str(raw_doc_id).strip()
            try:
                rank = int(item.get("rank")) if item.get("rank") not in (None, "") else i + 1
            except (TypeError, ValueError):
                rank = i + 1
            # title：优先 title，否则 raw_doc.title / raw_doc.references（离线常带的原文出处）
            title = str(item.get("title") or "").strip()
            if not title:
                raw_doc = item.get("raw_doc")
                if isinstance(raw_doc, dict):
                    title = str(_first_value(raw_doc, "title", "references") or "").strip()
            url = str(_first_value(item, "url", "link") or "").strip()
            if url == "#":
                url = ""
        else:
            continue
        if not content:
            continue
        normalized.append({
            "doc_id": doc_id, "content": content, "rank": rank,
            "title": title, "url": url, "_generated": generated,
        })
    return _dedupe_context_docs(normalized)


def _empty_retrieval(raw):
    """区分空召回和带有数据但无法解析的召回，不改变原有降级规则。"""
    if raw is None or raw == [] or raw == {}:
        return True
    if isinstance(raw, str):
        return raw.strip() in ("", "-", "null", "None")
    if not isinstance(raw, dict):
        return False
    containers = ("ccSearch", "cc_search", "ccsearch", "kb")
    lists = ("hierHits", "hier_hits", "grepHits", "grep_hits", "hits", "kb_hits")
    found = False
    for name in containers + lists:
        if name not in raw:
            continue
        found = True
        value = raw[name]
        if name in containers:
            if not _empty_retrieval(value):
                return False
        elif value not in (None, [], ""):
            return False
    return found


def _resolve_case_context(data_item):
    """优先使用第一个能解析出文档的来源，空字段不遮挡后续有效召回。"""
    candidates = [(key, data_item.get(key)) for key in ("retrieved_context", "context")
                  if key in data_item]
    top = {k: data_item[k] for k in ("ccSearch", "cc_search", "ccsearch", "kb",
                                      "hierHits", "hier_hits", "grepHits", "grep_hits",
                                      "hits", "kb_hits") if k in data_item}
    if top:
        candidates.append(("top_level", top))
    bad_source = ""
    for source, raw in candidates:
        if isinstance(raw, str):
            text = raw.strip()
            if text.startswith(("{", "[")):
                try:
                    raw = json.loads(text)
                except ValueError:
                    # 不把损坏的结构化召回当成一篇有依据的文档。保留普通的 [标题] 正文。
                    if text.startswith(("{", "[{", '["')) or re.match(r'^\[\s*\{', text):
                        bad_source = bad_source or source
                        continue
        if _empty_retrieval(raw):
            continue
        docs = _normalize_context(raw)
        if docs:
            return docs, source, "ok"
        bad_source = bad_source or source
    if bad_source:
        return [], bad_source, "unrecognized"
    return [], candidates[0][0] if candidates else "", "empty"


def _format_context(context):
    """把归一化召回渲染成带编号/doc_id 的文本块，供 prompt 注入。"""
    if not context:
        return "（无召回上下文）"
    lines = []
    for c in context:
        head = f"[{c['doc_id']}]"
        if c.get("title"):
            head += f" {c['title']}"
        lines.append(f"{head}\n{c['content']}")
    return "\n\n".join(lines)


# ============================================================================
# Grader Prompt 模板（<<PLACEHOLDER>> 占位，避免 str.format 被 {} 撑破）
# ============================================================================

INTENT_MATCH_PROMPT = """你是采销工作台的用户体验审核员，判断答案是否直接回答了用户问的那件事。

【用户问题】
<<QUERY>>

【AI 回答】
<<ANSWER>>

第一步：先判断用户输入类型
- 关键词/短语型（无问号、无动词、字数 <= 8，如"促销查询" "调价" "阈值" "厂家直送"）
- 问句型（含疑问词/问号/动词，如"怎么调价？" "审核时长多久？"）

第二步：按类型套用不同标准

【关键词/短语型 query 标准】用户没给完整问句，判定核心是"回答有没有落到这个关键词的主题上、给出主导性说明"：
- 完全回答：答案围绕该关键词主题，给出主导性的直接说明（如概念解释/操作路径/入口/规则），即使内容宽泛也算
- 部分回答：答案只沾边、绕圈或答的是同名不同义的东西
- 未回答：答案完全跑题、答非所问、或拒答未说明

【问句型 query 标准】用户给了完整问句，判定核心是"有没有直接答那个问句"：
- 完全回答：明确针对用户问的那件事给出直接结论/操作
- 部分回答：涉及主题但绕圈/回避/给相关信息但未直接答
- 未回答：答非所问/跑题/拒答未说明理由
- 典型陷阱：
  - "商品能否调价？" → 答"调价需满足以下条件…"若未明说"能/不能" → 部分回答
  - "主图视频审核时长？" → 答"审核流程包括 A/B/C"若未给数字 → 部分回答

严格输出 JSON，不要输出其他任何内容：
{
  "query_type":  "关键词" 或 "问句",
  "label":  "完全回答" 或 "部分回答" 或 "未回答",
  "reason": "简要理由"
}
"""

# ============================================================================
# v2 范围归类清单 —— 必答分组（对齐评分标准表：分组选答，组内至少覆盖一项）
#   基础概念和规则介绍：必答1 = 1.1-1.3 概念 + 2.1-2.3 规则（6 选 1）
#   系统操作          ：必答1 同上 + 必答2 = 3.1 操作入口 / 3.2 实操步骤（2 选 1）
#   3.3 系统验证 / 4.x 帮助 / 5.0 其他：可答（不参与必答判定）
# ============================================================================

KB_SUBTYPE_TAXONOMY = [
    ("1.1", "概念", "定义 / 黑话解释"),
    ("1.2", "概念", "出现范围说明 / 场景分流说明"),
    ("1.3", "概念", "相关 / 近似概念区别说明"),
    ("2.1", "规则", "明确结论 / 差异对比"),
    ("2.2", "规则", "相关规则条款内容"),
    ("2.3", "规则", "注意事项（适用场景、适用角色、风险提示、违反后果）"),
    ("3.1", "系统操作", "操作入口链接 / 路径"),
    ("3.2", "系统操作", "实操前提条件 / 步骤 / 权限获取说明"),
    ("3.3", "系统操作", "系统验证结果"),
    ("4.1", "帮助", "常见问题及应对方式 / 相近案例"),
    ("4.2", "帮助", "对接人 / 群信息"),
    ("4.3", "帮助", "转单求助路径"),
    ("4.4", "帮助", "人工咨询入口"),
    ("4.5", "帮助", "参考文档"),
    ("5.0", "其他", "其他内容"),
]

# 每组内至少一个子类型 label == "覆盖" 即满足该必答组；任一组不满足 → 0 分
KB_QUERY_TYPE_REQUIRED_GROUPS = {
    "基础概念和规则介绍": [
        ("必答1", ["1.1", "1.2", "1.3", "2.1", "2.2", "2.3"]),
    ],
    "系统操作": [
        ("必答1", ["1.1", "1.2", "1.3", "2.1", "2.2", "2.3"]),
        ("必答2", ["3.1", "3.2"]),
    ],
}
# query 类型判不出时兜底按「基础概念和规则介绍」处理（必答组更少，不冤枉）
KB_QUERY_TYPE_DEFAULT = "基础概念和规则介绍"

KB_COVERAGE_PROMPT = """你是采销工作台的知识库评测员，按「范围归类清单」判断 AI 回答对各子类型的覆盖情况。

【用户问题】
<<QUERY>>

【AI 回答】
<<ANSWER>>

第一步：判断 query 类型（query_type）
- 基础概念和规则介绍：问"是什么 / 有什么规则"，如概念定义、规则条款、注意事项
- 系统操作：问"怎么干"，如操作步骤、入口路径、权限获取、系统验证

第二步：逐项判断 AI 回答是否覆盖下列 9 个子类型（每项都要判，不得遗漏）：
- 1.1 概念：定义 / 黑话解释
- 1.2 概念：出现范围说明 / 场景分流说明
- 1.3 概念：相关 / 近似概念区别说明
- 2.1 规则：明确结论 / 差异对比
- 2.2 规则：相关规则条款内容
- 2.3 规则：注意事项（适用场景、适用角色、风险提示、违反后果）
- 3.1 系统操作：操作入口链接 / 路径
- 3.2 系统操作：实操前提条件 / 步骤 / 权限获取说明
- 3.3 系统操作：系统验证结果

判定口径：
- 只看内容是否涵盖，不要求回答按编号分段或出现"概念/规则"字样
- 回答中出现了符合该子类型定义的实质内容（哪怕简短）即判"覆盖"
- 触及该子类型但内容明显不完整 / 含糊，判"部分覆盖"
- 回答中完全没有该子类型的内容，判"未覆盖"
- 子类型内容与 query 主题无关时照实判"未覆盖"即可（哪些子类型必答由 query 类型决定，不在本步考虑）

严格输出 JSON，不要输出其他任何内容：
{
  "query_type": "基础概念和规则介绍" 或 "系统操作",
  "coverage": [
    {"id": "1.1", "label": "覆盖" 或 "部分覆盖" 或 "未覆盖", "reason": "简要理由"},
    ... 共 9 项，id 依次为 1.1、1.2、1.3、2.1、2.2、2.3、3.1、3.2、3.3 ...
  ]
}
"""

# 合并版（核心 4 grader 共用 1 次调用）：intent_match / answer_completeness /
# structure_ux / context_consistency 原本各 1 次模型调用，合并后单条 case 少 3 次请求。
# 任一段缺失或整批失败时，调用侧只对缺失项回退到原单 grader 路径，口径不变。
KB_CORE_GRADERS_PROMPT = """你是采销工作台的知识库评测员，请依次完成四项判定，并严格按 JSON 输出。

【用户问题】
<<QUERY>>

【AI 回答】
<<ANSWER>>

【召回文档集】
<<CONTEXT>>

────────────────────────
任务1｜意图匹配（intent_match）
先判断用户输入类型：
- 关键词/短语型（无问号、无动词、字数 <= 8，如"促销查询" "调价" "阈值"）
- 问句型（含疑问词/问号/动词，如"怎么调价？" "审核时长多久？"）
判定标准：
- 关键词/短语型：完全回答=围绕该关键词主题给出主导性说明（概念/路径/入口/规则均可）；
  部分回答=只沾边、绕圈或答同名不同义；未回答=跑题、答非所问或拒答未说明
- 问句型：完全回答=直接针对所问给出结论/操作；部分回答=涉及主题但绕圈、回避、
  只给相关信息未直接回答；未回答=答非所问、跑题或拒答未说明
- 典型陷阱：问"能否调价"只列条件未说能不能 → 部分回答；问"审核时长"只讲流程未给数字 → 部分回答

────────────────────────
任务2｜必答覆盖（answer_completeness）
第一步判断 query_type：基础概念和规则介绍（问"是什么/有什么规则"）或 系统操作（问"怎么干"）。
第二步逐项判断回答是否覆盖下列 9 个子类型（每项都要判，不得遗漏）：
- 1.1 概念：定义 / 黑话解释
- 1.2 概念：出现范围说明 / 场景分流说明
- 1.3 概念：相关 / 近似概念区别说明
- 2.1 规则：明确结论 / 差异对比
- 2.2 规则：相关规则条款内容
- 2.3 规则：注意事项（适用场景、适用角色、风险提示、违反后果）
- 3.1 系统操作：操作入口链接 / 路径
- 3.2 系统操作：实操前提条件 / 步骤 / 权限获取说明
- 3.3 系统操作：系统验证结果
判定口径：只看内容是否涵盖，不要求按编号分段或出现"概念/规则"字样；
有符合定义的实质内容（哪怕简短）即"覆盖"；触及但明显不完整/含糊为"部分覆盖"；
完全没有为"未覆盖"；与 query 主题无关时照实判"未覆盖"。

────────────────────────
任务3｜表达体验（structure_ux）
4 个维度各 1 分，满分 4：结构清晰 / 无冗余 / 术语一致 / 长度适中。

────────────────────────
任务4｜召回一致性（context_consistency）
必须锚定"就该用户问题而言"，不要把措辞、时态、详略差异判成矛盾：
一致 / 部分矛盾（个别关键陈述冲突）/ 完全矛盾（核心结论相互对立）。

────────────────────────
严格输出以下 JSON，不要输出其他任何内容；所有 reason 控制在 20 字以内：
{
  "intent_match": {"query_type": "关键词 或 问句",
                   "label": "完全回答 或 部分回答 或 未回答",
                   "reason": "简要理由"},
  "answer_completeness": {"query_type": "基础概念和规则介绍 或 系统操作",
                          "coverage": [
    {"id": "1.1", "label": "覆盖 或 部分覆盖 或 未覆盖", "reason": "覆盖项填 -，其余填简要理由"},
    ... 共 9 项，id 依次为 1.1、1.2、1.3、2.1、2.2、2.3、3.1、3.2、3.3 ...
  ]},
  "structure_ux": {"score": 0 到 4 的整数,
                   "per_dim": {"结构清晰": 0或1, "无冗余": 0或1, "术语一致": 0或1, "长度适中": 0或1},
                   "reason": "简要理由"},
  "context_consistency": {"label": "一致 或 部分矛盾 或 完全矛盾",
                          "evidence": ["doc_0 说 X", "doc_1 说 non-X"],
                          "reason": "简要理由"}
}
"""

FAITHFULNESS_CLAIM_PROMPT = """你是采销工作台的答案审核员，把 AI 回答切成互不重叠的原子事实陈述（claim）。

【AI 回答】
<<ANSWER>>

切分规则：
- 一句话 = 一个 claim
- 含"因为/所以/需要"的复合句拆成"因/果"或"条件/动作"多个 claim
- 只切事实性陈述，忽略纯客套/免责/过渡句

严格输出 JSON，不要输出其他任何内容：
{
  "claims": [{"id": "c1", "text": "<claim 文本>"}]
}
"""

FAITHFULNESS_ENTAIL_PROMPT = """你是采销工作台的答案审核员，判断 claim 是否被召回上下文支持（蕴含）。

【召回上下文】
<<CONTEXT>>
<<LINK_VALIDATION>>

【待判 claim】
<<CLAIM>>

第一步，先给 claim 标注严格性（strict）：
- strict=true（高忠实度要求类别）：
  - 规则条款陈述：规则内容、要求、限制、阈值、处罚、准入等（对应范围归类 2.2）
  - 操作入口/路径陈述：入口链接、菜单路径、页面位置等（对应 3.1）
  - 操作前提/步骤/权限陈述：前提条件、操作步骤、权限获取方式等（对应 3.2）
- strict=false（宽松类别）：概念解释、注意事项、帮助类、总结性/常识性陈述等

第二步，按严格性分级判定：
- strict=true 的 claim：召回上下文中**必须有明确依据**，找不到明确依据即判「不支持」
  （规则/路径/步骤说错比不说更严重，不允许无中生有）。
  若注入了【链接验证结果】：claim 中描述的链接按验证结果为失效、或描述的路径与
  召回文档/验证结果不一致 → 判「不支持」。
- strict=false 的 claim：宽松处理——仅当召回与该 claim **明确矛盾**才判「不支持」；
  召回未提及但属公知常识/一般性表述 → 判「部分支持」，不算幻觉。

通用标签定义：
- 支持：召回上下文中有明确依据支持该 claim
- 部分支持：召回上下文部分沾边但不足以完全支持
- 不支持（无中生有）：按上述严格性分级判定
- 召回文本片段默认正确。

evidence_doc_id 必须原样拷贝【召回上下文】方括号内的文档编号，不得另编编号；无支持则填 null。

严格输出 JSON，不要输出其他任何内容：
{
  "strict":          true 或 false,
  "label":           "支持" 或 "部分支持" 或 "不支持",
  "evidence_doc_id": "<doc_id 或 null>",
  "evidence_span":   "<召回中的支持片段，无则空串>",
  "reason":          "简要理由"
}
"""

# 批量版（逐 claim 合并）：召回上下文只注入一次，一次判完 K 条 claim。
# 收益：K 次调用 → 1 次；且 CONTEXT 不再重复 K 遍，输入 token 大幅下降。
# 风险控制：claim 之间要求**独立判定、不得互相参照**，避免"一条支持看多了把另一条也判支持"；
# 漏判的 claim 由调用侧回退逐条补判（见 _entail_batch），失败语义与拆分前一致。
FAITHFULNESS_ENTAIL_BATCH_PROMPT = """你是采销工作台的答案审核员，逐条判断下列 claim 是否被召回上下文支持（蕴含）。

【召回上下文】
<<CONTEXT>>
<<LINK_VALIDATION>>

【待判 claim 清单】
<<CLAIMS>>

每条 claim 先标注严格性（strict），再分级判定：
- strict=true（高忠实度要求类别）：
  - 规则条款陈述：规则内容、要求、限制、阈值、处罚、准入等（对应范围归类 2.2）
  - 操作入口/路径陈述：入口链接、菜单路径、页面位置等（对应 3.1）
  - 操作前提/步骤/权限陈述：前提条件、操作步骤、权限获取方式等（对应 3.2）
- strict=false（宽松类别）：概念解释、注意事项、帮助类、总结性/常识性陈述等

分级判定规则：
- strict=true 的 claim：召回上下文中**必须有明确依据**，找不到明确依据即判「不支持」
  （规则/路径/步骤说错比不说更严重，不允许无中生有）。
  若注入了【链接验证结果】：claim 中描述的链接按验证结果为失效、或描述的路径与
  召回文档/验证结果不一致 → 判「不支持」。
- strict=false 的 claim：宽松处理——仅当召回与该 claim **明确矛盾**才判「不支持」；
  召回未提及但属公知常识/一般性表述 → 判「部分支持」，不算幻觉。

通用标签定义：
- 支持：召回上下文中有明确依据支持该 claim
- 部分支持：召回上下文部分沾边但不足以完全支持
- 不支持（无中生有）：按上述严格性分级判定
- 召回文本片段默认正确。

要求：
- 必须为**每一条** claim 各输出一条结果，一条都不能漏、不能合并
- 各条 claim 必须**独立判定**：不要因为相邻 claim 被支持就顺带判支持，也不要因整段答案观感好而放宽标准
- evidence_doc_id 必须原样拷贝【召回上下文】方括号内的文档编号，不得另编编号；无支持则填 null
- claim_id 原样回填清单里的编号

严格输出 JSON，不要输出其他任何内容：
{
  "claims": [
    {"claim_id": "<编号>", "strict": true 或 false,
     "label": "支持" 或 "部分支持" 或 "不支持",
     "evidence_doc_id": "<doc_id 或 null>", "evidence_span": "<召回中的支持片段，无则空串>",
     "reason": "简要理由"}
  ]
}
"""

STRUCTURE_UX_PROMPT = """你是采销工作台的内容体验审核员，从表达体验角度给 AI 回答打分。

【AI 回答】
<<ANSWER>>

4 个维度，各 1 分，满分 4：
- 结构清晰：合理分段/列表/标题
- 无冗余：不重复堆砌，无过多免责/客套
- 术语一致：同一概念前后表述一致
- 长度适中：与问题复杂度匹配，不过短不啰嗦

严格输出 JSON，不要输出其他任何内容：
{
  "score":   0 到 4 的整数,
  "per_dim": {"结构清晰": 0或1, "无冗余": 0或1, "术语一致": 0或1, "长度适中": 0或1},
  "reason":  "简要理由"
}
"""

CONTEXT_RELEVANCE_PROMPT = """你是采销工作台的检索质量审核员，判断本篇召回文档是否与用户问题相关。

【用户问题】
<<QUERY>>

【召回文档】
<<DOC>>

标签定义：
- 相关：直接回答问题或含解答所需关键信息
- 边缘：话题相关但不能直接解答
- 不相关：与问题无关或跑题

严格输出 JSON，不要输出其他任何内容：
{
  "label":  "相关" 或 "边缘" 或 "不相关",
  "reason": "简要理由"
}
"""

# 批量版（诊断项合并）：一次判完 N 篇，替代逐篇 N 次调用。
# context_relevance 是诊断项（score=None，不参与 overall 合成），合并只影响诊断标签，
# 不动评分口径；但仍要求「逐篇必有一条输出」，缺篇由调用侧补 unknown（见 _run_context_relevance）。
CONTEXT_RELEVANCE_BATCH_PROMPT = """你是采销工作台的检索质量审核员，逐篇判断下列召回文档是否与用户问题相关。

【用户问题】
<<QUERY>>

【召回文档列表】
<<DOCS>>

标签定义：
- 相关：直接回答问题或含解答所需关键信息
- 边缘：话题相关但不能直接解答
- 不相关：与问题无关或跑题

要求：
- 必须为**每一篇**文档各输出一条结果，一篇都不能漏、不能合并
- doc_id 原样回填列表里方括号中的编号

严格输出 JSON，不要输出其他任何内容：
{
  "docs": [
    {"doc_id": "<编号>", "label": "相关" 或 "边缘" 或 "不相关", "reason": "简要理由"}
  ]
}
"""

CONTEXT_CONSISTENCY_PROMPT = """你是采销工作台的知识库审核员，就用户问题判断召回文档之间是否存在互相矛盾的关键陈述。

【用户问题】
<<QUERY>>

【召回文档集】
<<CONTEXT>>

判定要点：必须锚定"就该用户问题而言"，不要把无关维度（措辞/时态/详略）判成矛盾。

标签定义：
- 一致：就该问题而言各文档陈述不冲突
- 部分矛盾：个别关键陈述冲突
- 完全矛盾：核心结论相互对立

严格输出 JSON，不要输出其他任何内容：
{
  "label":    "一致" 或 "部分矛盾" 或 "完全矛盾",
  "evidence": ["doc i 说 X", "doc j 说 non-X"],
  "reason":   "简要理由"
}
"""


# ============================================================================
# GraderResult 组装辅助
# ============================================================================

def _grader_result(flag, score, label, confidence, reasoning,
                   evidence=None, model=None, latency_ms=0, extra=None):
    """按附录 C 契约组装单个 GraderResult。"""
    result = {
        "score": score,
        "label": label,
        "confidence": confidence,
        "evidence": evidence or [],
        "reasoning": reasoning,
        "meta": {
            "prompt_version": PROMPT_VERSION,
            "model_version": model,
            "latency_ms": latency_ms,
        },
    }
    if flag == "faithfulness":
        result["meta"].update(pass_threshold=FAITHFULNESS_PASS_THRESHOLD,
                              score_policy=FAITHFULNESS_SCORE_POLICY)
    if extra:
        result.update(extra)
    return result


def _call_judge(client, prompt, flat_keys=None):
    """调用单个 judge，返回 (解析后 dict, 模型, 耗时ms, raw 原始文本)。

    raw 是模型的原始输出（未经 parse_json_output 剥壳），供报告层展示
    「模型原返回」与人审复现判断链路——不消费到评分。
    flat_keys：输出为扁平 JSON 时声明字段集，json.loads 失败可走正则兜底。
    """
    t0 = time.time()
    raw, model = client.complete(prompt, temperature=JUDGE_TEMPERATURE)
    latency_ms = int((time.time() - t0) * 1000)
    data = parse_json_output(raw, flat_keys=flat_keys)
    return data, model, latency_ms, raw


def _map_concurrent(worker, items, max_workers=LLM_MAX_WORKERS):
    """把 worker(index, item) 并发跑在 items 上，返回与输入**同序**的结果列表。

    单 case 内 LLM 调用并发用（faithfulness 逐 claim / context_relevance 逐篇），
    压 §7 的串行 180s 超时墙。worker 内部应自己 try/except 兜底——本函数不吞异常：
    worker 抛出会原样透传，由调用侧决定该 grader 整体失败逻辑。
    保序（非 as_completed）：per_doc_labels 的 rank、claim 顺序对下游有意义。
    """
    if not items:
        return []
    if len(items) == 1:
        return [worker(0, items[0])]
    results = [None] * len(items)
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
        future_to_idx = {ex.submit(worker, i, it): i for i, it in enumerate(items)}
        for fut in concurrent.futures.as_completed(future_to_idx):
            idx = future_to_idx[fut]
            results[idx] = fut.result()
    return results


# ============================================================================
# Grader 1：link_validity（内容质量·Gate·Code，0 LLM）
# v2 默认：链接默认有效，不做可达性探测，恒判 1。
# 数据集传入链接验证结果时按结果评分：部分失效→0，全部失效→-1（无中生有等价信号）。
# ============================================================================

URL_REGEX = re.compile(r"https?://[^\s\)\]\}<>\"'）】]+", re.IGNORECASE)


def _parse_link_validation(data_item):
    """解析数据集传入的链接验证结果（可选字段，缺省返回 None 走 v2 默认信任）。

    兼容别名: link_validation_result / link_validation / link_check_result / link_check
    兼容格式:
      - list[dict]: [{"url": "...", "valid": true/false, "note": "..."}]（valid 也可用
        status/status_code 字段: 数值 2xx 视为有效, 字符串 "有效"/"valid" 视为有效）
      - list[str]:  每项即一条 URL（出现在清单里视为有效）
      - dict:       {url: bool 或 状态描述}
      - str:        JSON 字符串（离线数据集常用, 自动剥壳）
    返回: [{url, valid(bool), note(str)}] 或 None
    """
    raw = None
    for k in ("link_validation_result", "link_validation",
              "link_check_result", "link_check"):
        v = data_item.get(k)
        if v not in (None, "", "-", []):
            raw = v
            break
    if raw is None:
        return None
    if isinstance(raw, str):
        try:
            raw = parse_json_output(raw)
        except Exception:  # noqa: BLE001 —— 非法 JSON 视为无验证结果
            return None
    items = []
    try:
        if isinstance(raw, dict):
            for url, st in raw.items():
                items.append({"url": str(url), "valid": bool(st), "note": ""})
        elif isinstance(raw, list):
            for it in raw:
                if isinstance(it, str):
                    items.append({"url": it.strip(), "valid": True, "note": ""})
                elif isinstance(it, dict):
                    url = str(it.get("url") or it.get("link") or "").strip()
                    if not url:
                        continue
                    st = it.get("valid")
                    if st is None:
                        st = it.get("status", it.get("status_code"))
                    if isinstance(st, bool):  # bool 是 int 子类, 必须先于数值判断
                        valid = st
                    elif isinstance(st, str):
                        valid = st.strip().lower() in ("true", "valid", "ok", "成功", "有效", "200")
                    elif isinstance(st, (int, float)):
                        valid = 200 <= int(st) < 300
                    else:
                        valid = bool(st)
                    items.append({"url": url, "valid": valid,
                                  "note": str(it.get("note") or it.get("reason") or "")})
    except Exception:  # noqa: BLE001
        return None
    return items or None


def _run_link_validity(answer, link_validation=None):
    """Grader 1: 链接有效性。

    v2 默认: 链接默认有效, 不校验可达性, 恒 1 分（链接失效 -1 的路径已删除）。
    当数据集传入链接验证结果时（link_validation 非空）, 按验证结果评分:
      - 全部有效 → 1（validated）
      - 部分失效 → 0（partial_invalid, 有真实依据的扣分, 不判 -1）
      - 全部失效 → -1（all_invalid, 输出链接全为编造的等价信号）
    extra.urls 输出答案中全部 URL 及其验证状态, 供报告「输出链接列表」展示。
    """
    urls = URL_REGEX.findall(answer or "")
    urls = list(dict.fromkeys(u.rstrip(".，,。;；") for u in urls))  # 去重 + 去尾标点
    if not link_validation:
        return _grader_result(
            "link_validity", 1, "default_valid", "high",
            f"v2 标准：链接默认有效，不校验可达性（答案含 {len(urls)} 条 URL）",
            extra={"valid_rate": 1.0, "url_count": len(urls),
                   "urls": [{"url": u, "valid": None, "note": "未验证(默认有效)"} for u in urls],
                   "has_validation": False},
        )
    val_by_url = {it["url"]: it for it in link_validation}
    url_rows = []
    for u in urls:
        it = val_by_url.get(u) or val_by_url.get(u.rstrip("/")) \
            or val_by_url.get(u + "/")
        url_rows.append({
            "url": u,
            "valid": (it["valid"] if it else None),
            "note": (it.get("note") or "") if it else "验证结果未覆盖该链接(默认有效)",
        })
    n_urls = len(url_rows)
    checked = [r for r in url_rows if r["valid"] is not None]
    n_bad = sum(1 for r in checked if not r["valid"])
    n_checked = len(checked)
    if n_checked == 0:
        # 验证结果存在但未覆盖答案中的任何 URL → 退回默认信任
        return _grader_result(
            "link_validity", 1, "default_valid", "high",
            f"链接验证结果未覆盖答案中的 {n_urls} 条 URL，按默认有效处理",
            extra={"valid_rate": 1.0, "url_count": n_urls, "urls": url_rows,
                   "has_validation": True, "covered": 0},
        )
    valid_rate = (n_checked - n_bad) / n_checked
    if n_bad == 0:
        score, label = 1, "validated"
        conf = "high"
        reason = f"链接验证结果：{n_checked} 条 URL 全部有效"
    elif n_bad == n_checked and n_checked == n_urls:
        score, label = -1, "all_invalid"
        conf = "high"
        reason = f"链接验证结果：答案中 {n_urls} 条 URL 全部失效（链接整体无中生有）"
    else:
        score, label = 0, "partial_invalid"
        conf = "mid"
        reason = f"链接验证结果：{n_bad}/{n_checked} 条 URL 失效（有效率 {valid_rate:.0%}）"
    return _grader_result(
        "link_validity", score, label, conf, reason,
        extra={"valid_rate": round(valid_rate, 4), "url_count": n_urls,
               "invalid_count": n_bad, "checked_count": n_checked,
               "urls": url_rows, "has_validation": True, "covered": n_checked},
    )


# ============================================================================
# Grader 2：intent_match（生成质量·Gate·ScoreModel，1 call，置信固定 mid）
# ============================================================================

# v2：未回答/部分回答都属于「未包含必答点」，判 0 不再判 -1（-1 仅保留给无中生有）
_INTENT_LABEL_SCORE = {"完全回答": 1, "部分回答": 0, "未回答": 0}


def _run_intent_match(client, query, answer):
    prompt = _render(INTENT_MATCH_PROMPT, {"QUERY": str(query), "ANSWER": str(answer)})
    try:
        data, model, latency_ms, raw = _call_judge(
            client, prompt, flat_keys=("query_type", "label", "reason"))
    except Exception as e:  # noqa: BLE001 —— Gate 判定失败 → score=null，进人工
        return _grader_result(
            "intent_match", None, "judge_failed", "low",
            f"意图匹配判定异常：{type(e).__name__}: {e}",
            extra={"raw_outputs": [{"stage": "intent_match", "prompt": prompt,
                                    "raw": None, "model": None, "latency_ms": 0,
                                    "error": f"{type(e).__name__}: {e}"}]},
        )
    raw_outputs = [{"stage": "intent_match", "prompt": prompt, "raw": raw,
                    "model": model, "latency_ms": latency_ms}]
    return _build_intent_match(data, model, latency_ms, raw_outputs)


def _build_intent_match(data, model, latency_ms, raw_outputs):
    """把 intent_match 的模型输出映射成 grader 结果（供单独调用与合并调用共用）。"""
    label = str(data.get("label") or "").strip()
    score = _INTENT_LABEL_SCORE.get(label)
    if score is None:
        return _grader_result(
            "intent_match", None, "parse_failed", "low",
            f"意图匹配 label 非预期值：{label}",
            extra={"raw_outputs": raw_outputs},
        )
    return _grader_result(
        "intent_match", score, label, "mid",
        str(data.get("reason") or ""), model=model, latency_ms=latency_ms,
        extra={"query_type": str(data.get("query_type") or "").strip(),
               "raw_outputs": raw_outputs},
    )


# ============================================================================
# Grader 5：structure_ux（生成质量·Score·ScoreModel，1 call，置信固定 mid）
# ============================================================================

def _run_structure_ux(client, answer):
    prompt = _render(STRUCTURE_UX_PROMPT, {"ANSWER": str(answer)})
    try:
        data, model, latency_ms, raw = _call_judge(client, prompt)
    except Exception as e:  # noqa: BLE001 —— Score 判定失败：不否决，记 null 由合成侧兜底
        return _grader_result(
            "structure_ux", None, "judge_failed", "low",
            f"表达体验判定异常：{type(e).__name__}: {e}",
            extra={"raw_outputs": [{"stage": "structure_ux", "prompt": prompt,
                                    "raw": None, "model": None, "latency_ms": 0,
                                    "error": f"{type(e).__name__}: {e}"}]},
        )
    raw_outputs = [{"stage": "structure_ux", "prompt": prompt, "raw": raw,
                    "model": model, "latency_ms": latency_ms}]
    return _build_structure_ux(data, model, latency_ms, raw_outputs)


def _build_structure_ux(data, model, latency_ms, raw_outputs):
    """把 structure_ux 的模型输出映射成 grader 结果（供单独调用与合并调用共用）。"""
    try:
        raw_score = float(data.get("score"))
    except (TypeError, ValueError):
        return _grader_result(
            "structure_ux", None, "parse_failed", "low",
            f"表达体验 score 非数值：{data.get('score')}",
            extra={"raw_outputs": raw_outputs},
        )
    # 门槛：raw_score 是 0-4 整数（LLM 4 维各 0/1 加总）。
    # >=3 判 pass：4 维里 3 项达标即算 good。to-B 场景答案覆盖多角色/多场景时
    # 常在"术语一致/长度适中"上被扣 1 项，人工眼里这不构成拒 pass 的理由；
    # 门槛 3.5（等价于 4/4 全过）过严，sample-20 v3 实测 90% 卡在这里。
    # >=2 判 acceptable：一半维度达标；<2 判 poor。
    # v2：表达体验问题不属于「错误」，最低判 0，不再判 -1（-1 仅保留给无中生有）。
    if raw_score >= 3:
        score, label = 1, "good"
    else:
        score, label = 0, ("acceptable" if raw_score >= 2 else "poor")
    return _grader_result(
        "structure_ux", score, label, "mid",
        str(data.get("reason") or ""), model=model, latency_ms=latency_ms,
        extra={"raw_score": raw_score, "per_dim": data.get("per_dim") or {},
               "raw_outputs": raw_outputs},
    )


# ============================================================================
# Grader 7：context_consistency（内容质量·诊断·LabelModel，1 call，默认高置信）
# ============================================================================

def _run_context_consistency(client, query, context):
    if not context:
        return _grader_result(
            "context_consistency", None, "no_context", "high",
            "无召回上下文，诊断跳过",
        )
    prompt = _render(CONTEXT_CONSISTENCY_PROMPT, {
        "QUERY": str(query), "CONTEXT": _format_context(context),
    })
    try:
        data, model, latency_ms, raw = _call_judge(client, prompt)
    except Exception as e:  # noqa: BLE001 —— 诊断失败不影响 overall
        return _grader_result(
            "context_consistency", None, "judge_failed", "low",
            f"召回一致性判定异常：{type(e).__name__}: {e}",
            extra={"raw_outputs": [{"stage": "context_consistency", "prompt": prompt,
                                    "raw": None, "model": None, "latency_ms": 0,
                                    "error": f"{type(e).__name__}: {e}"}]},
        )
    raw_outputs = [{"stage": "context_consistency", "prompt": prompt, "raw": raw,
                    "model": model, "latency_ms": latency_ms}]
    return _build_context_consistency(data, model, latency_ms, raw_outputs)


def _build_context_consistency(data, model, latency_ms, raw_outputs):
    """把 context_consistency 的模型输出映射成 grader 结果（供单独调用与合并调用共用）。"""
    label = str(data.get("label") or "").strip()
    # 诊断不进 overall，score 语义为「是否含矛盾」：一致=1 / 部分矛盾=0 / 完全矛盾=-1
    score = {"一致": 1, "部分矛盾": 0, "完全矛盾": -1}.get(label)
    return _grader_result(
        "context_consistency", score, label, "high",
        str(data.get("reason") or ""),
        evidence=data.get("evidence") or [], model=model, latency_ms=latency_ms,
        extra={"raw_outputs": raw_outputs},
    )


# ============================================================================
# Grader 3：answer_completeness（生成质量·Gate·ScoreModel，1 call，置信固定 mid）
# v2：不再拆子问。先判 query 类型（基础概念和规则介绍 / 系统操作），再按范围归类
#     清单逐项判 9 个子类型覆盖；必答采用「分组选答」——每组内至少一个子类型
#     「覆盖」即满足：
#       基础概念和规则介绍 → 必答1（1.1-2.3 六选一）
#       系统操作          → 必答1 + 必答2（3.1/3.2 二选一）
#     任一必答组未满足 → 0 分。3.3/4.x/5.0 可答。
# ============================================================================

def _run_answer_completeness(client, query, answer):
    prompt = _render(KB_COVERAGE_PROMPT, {"QUERY": str(query), "ANSWER": str(answer)})
    try:
        data, model, latency_ms, raw = _call_judge(client, prompt)
    except Exception as e:  # noqa: BLE001 —— Gate 判定失败 → null，进人工
        return _grader_result(
            "answer_completeness", None, "judge_failed", "low",
            f"子类型覆盖判定异常：{type(e).__name__}: {e}",
            extra={"raw_outputs": [{"stage": "kb_coverage", "prompt": prompt,
                                    "raw": None, "model": None, "latency_ms": 0,
                                    "error": f"{type(e).__name__}: {e}"}]},
        )
    raw_outputs = [{"stage": "kb_coverage", "prompt": prompt, "raw": raw,
                    "model": model, "latency_ms": latency_ms}]
    return _build_answer_completeness(data, model, latency_ms, raw_outputs)


def _build_answer_completeness(data, model, latency_ms, raw_outputs):
    """把 answer_completeness 的模型输出映射成 grader 结果（供单独调用与合并调用共用）。"""
    qtype = str(data.get("query_type") or "").strip()
    if qtype not in KB_QUERY_TYPE_REQUIRED_GROUPS:
        qtype = KB_QUERY_TYPE_DEFAULT
    required_groups = KB_QUERY_TYPE_REQUIRED_GROUPS[qtype]

    coverage = [
        c for c in (data.get("coverage") or [])
        if isinstance(c, dict) and str(c.get("id") or "").strip()
    ]
    if not coverage:
        return _grader_result(
            "answer_completeness", None, "parse_failed", "low",
            "子类型覆盖判定无有效输出",
            extra={"raw_outputs": raw_outputs},
        )
    cov_map = {str(c.get("id")).strip(): c for c in coverage}

    # 必答判定：分组选答 —— 组内至少一个子类型 label ==「覆盖」即满足该组；
    # 部分覆盖不计入达标（与覆盖口径一致：触及但不完整不算答上）
    def _covered(sid):
        return str((cov_map.get(sid) or {}).get("label") or "").strip() == "覆盖"

    groups_status = [
        {
            "group": gname,
            "options": list(opts),
            "satisfied": any(_covered(s) for s in opts),
            "covered": [s for s in opts if _covered(s)],
        }
        for gname, opts in required_groups
    ]
    missing_groups = [g for g in groups_status if not g["satisfied"]]
    coverage_rate = (
        (len(groups_status) - len(missing_groups)) / len(groups_status)
        if groups_status else 1.0
    )

    score = 0 if missing_groups else 1
    label = "complete" if score == 1 else "missing_required"

    def _group_desc(g):
        return f"{g['group']}({'/'.join(g['options'])})"

    missing_desc = "、".join(_group_desc(g) for g in missing_groups)
    reasoning = (
        f"query类型={qtype}；必答组 {len(groups_status)} 组，已满足 {len(groups_status) - len(missing_groups)} 组"
        + (f"，未满足：{missing_desc}（组内需至少覆盖一项）" if missing_groups else "，必答组全部满足")
        + f"；必答组满足率={coverage_rate:.2f}"
    )
    return _grader_result(
        "answer_completeness", score, label, "mid", reasoning,
        evidence=coverage, model=model, latency_ms=latency_ms,
        extra={
            "query_type": qtype,
            "required_groups": [
                {"group": g["group"], "options": g["options"], "satisfied": g["satisfied"]}
                for g in groups_status
            ],
            "missing_groups": [_group_desc(g) for g in missing_groups],
            "coverage_rate": round(coverage_rate, 4),
            "raw_outputs": raw_outputs,
        },
    )


# ============================================================================
# 核心 4 grader 合并调用（intent_match / answer_completeness / structure_ux /
# context_consistency）：1 次模型调用产出 4 份结果，减少单条 case 的请求数。
# 缺段或整批失败时只对缺失项回退到原单 grader 路径，判定口径与改造前一致。
# ============================================================================

def _run_core_graders(client, query, answer, context):
    ctx_text = _format_context(context) if context else "（无召回上下文）"
    prompt = _render(KB_CORE_GRADERS_PROMPT, {
        "QUERY": str(query), "ANSWER": str(answer), "CONTEXT": ctx_text,
    })
    batch_error = None
    try:
        data, model, latency_ms, _raw = _call_judge(client, prompt)
    except Exception as e:  # noqa: BLE001 —— 整批失败：回退到单 grader 调用
        data, model, latency_ms = {}, None, 0
        batch_error = f"{type(e).__name__}: {e}"

    builders = (
        ("intent_match", _build_intent_match),
        ("answer_completeness", _build_answer_completeness),
        ("structure_ux", _build_structure_ux),
        ("context_consistency", _build_context_consistency),
    )
    results = {}
    for name, builder in builders:
        section = data.get(name)
        if not isinstance(section, dict):
            continue
        rec = {
            "stage": f"core:{name}",
            "raw": json.dumps(section, ensure_ascii=False),
            "model": model,
            "latency_ms": latency_ms,
        }
        # 合并后的 prompt 只落一份，避免 4 份重复把 evaluator_result 撑大
        if name == "intent_match":
            rec["prompt"] = prompt
        if batch_error:
            rec["error"] = batch_error
        results[name] = builder(section, model, latency_ms, [rec])

    # context 为空时统一走本地 no_context，不依赖批量输出
    if not context:
        results["context_consistency"] = _run_context_consistency(client, query, context)

    fallback = {
        "intent_match": lambda: _run_intent_match(client, query, answer),
        "answer_completeness": lambda: _run_answer_completeness(client, query, answer),
        "structure_ux": lambda: _run_structure_ux(client, answer),
        "context_consistency": lambda: _run_context_consistency(client, query, context),
    }
    for name, _ in builders:
        if name not in results:
            results[name] = fallback[name]()
    return results


# ============================================================================
# Grader 4：faithfulness（生成质量·Gate·claim 蕴含，2 call（切 claim + 批量蕴含），两维木桶置信，核心）
# ============================================================================


def _link_validation_block(link_validation):
    """把链接验证结果渲染成蕴含 prompt 的附加上下文块（无验证结果返回空串）。"""
    if not link_validation:
        return ""
    lines = ["", "【链接验证结果（平台实测，默认可信）】"]
    for it in link_validation:
        state = "有效" if it.get("valid") else "失效"
        note = f"（{it.get('note')}）" if it.get("note") else ""
        lines.append(f"- {it.get('url')} → {state}{note}")
    return "\n".join(lines)


def _claim_strict(claim_text, llm_strict):
    """claim 严格性采用模型布尔值。仅缺少有效标记时按分类推断。

    严格类别 = 规则条款(2.2) / 操作入口路径(3.1) / 操作前提步骤权限(3.2) 的陈述，
    仅在总支持率不足35%时，严格类不支持会使忠实度判为-1；总支持率达标优先判1。
    LLM 漏输出 strict 字段时按启发式兜底: 分类为「规则/系统操作」→ 严格（宁严勿漏）。
    """
    if llm_strict:
        return True
    if llm_strict is None:  # LLM 未输出该字段（旧模型/漏判）→ 启发式兜底
        return _classify_chunk("", claim_text) in ("规则", "系统操作")
    return False


def _match_doc_id(value, known_ids, aliases=None):
    """只解析存在的编号。接受模型连同外层方括号一起复制的编号，优先精确匹配。"""
    if value is None:
        return None
    text = str(value).strip()
    candidates = [text]
    if text.startswith("[") and text.endswith("]"):
        candidates.append(text[1:-1].strip())
    for key in candidates:
        if aliases and key in aliases:
            return aliases[key]
        if key in known_ids:
            return key
    return None


def _run_faithfulness(client, embed_client, answer, context, link_validation=None):
    if not context:
        # 无召回时忠实度记 null，降级合成时跳过本项
        return _grader_result(
            "faithfulness", None, "no_context", "low",
            "无召回上下文，忠实度不计分，降级合成时跳过本项",
        )
    # Step1 切 claim
    claim_prompt = _render(FAITHFULNESS_CLAIM_PROMPT, {"ANSWER": str(answer)})
    try:
        claim_data, claim_model, claim_ms, claim_raw = _call_judge(client, claim_prompt)
    except Exception as e:  # noqa: BLE001
        return _grader_result(
            "faithfulness", None, "judge_failed", "low",
            f"claim 切分异常：{type(e).__name__}: {e}",
            extra={"raw_outputs": [{"stage": "split_claims", "prompt": claim_prompt,
                                    "raw": None, "model": None, "latency_ms": 0,
                                    "error": f"{type(e).__name__}: {e}"}]},
        )
    raw_outputs = [{"stage": "split_claims", "prompt": claim_prompt, "raw": claim_raw,
                    "model": claim_model, "latency_ms": claim_ms}]
    claims = [
        c for c in (claim_data.get("claims") or [])
        if isinstance(c, dict) and str(c.get("text") or "").strip()
    ]
    if not claims:
        # 无事实性 claim（纯客套/空答）→ 无可核对内容，视为忠实（无幻觉风险）
        return _grader_result(
            "faithfulness", 1, "no_claim", "mid",
            "答案无事实性 claim，无幻觉风险",
            extra={"claims": [], "supported_rate": 1.0, "unsupported_rate": 0.0,
                   "raw_outputs": raw_outputs},
        )

    # Step2 判蕴含：默认**批量 1 次**判完所有 claim（原为逐 claim 各 1 次）；
    #   批量失败 / 模型漏判 / claim_id 对不上时，只对缺的那几条回退逐条补判。
    #   兜底仍失败时记 unknown，继续计入分母。
    ctx_by_id = {c["doc_id"]: c for c in context}
    # judge 使用独立、简短的文档编号，防止把 source#i 等真实 ID 改写为 doc_i。
    # 别名不能与任一真实 ID 碰撞，返回真实 ID 的兼容路径才不会错绑到别篇文档。
    judge_id_prefix = "kb_ctx_"
    reserved = {str(key).strip("[] ") for key in ctx_by_id}
    while any(f"{judge_id_prefix}{i}" in reserved for i in range(len(context))):
        judge_id_prefix = "_" + judge_id_prefix
    judge_context = []
    judge_to_original_id = {}
    for i, doc in enumerate(context):
        judge_doc_id = f"{judge_id_prefix}{i}"
        judge_to_original_id[judge_doc_id] = doc["doc_id"]
        judge_context.append({**doc, "doc_id": judge_doc_id})
    ctx_text = _format_context(judge_context)
    ctx_text = ctx_text + _link_validation_block(link_validation)
    used_model_box = {"model": claim_model}

    def _claim_id(i, c):
        return str(c.get("id") or f"c{i+1}")

    def _claim_row(cid, claim_text, label, evidence_doc_id, evidence_span,
                   llm_strict=None, error=None):
        evidence_doc_id = None if evidence_doc_id in ("null", "None", "", None) else evidence_doc_id
        if evidence_doc_id is not None:
            evidence_doc_id = str(evidence_doc_id).strip()
            resolved = _match_doc_id(evidence_doc_id, ctx_by_id, judge_to_original_id)
            if resolved is None:
                # 不凭数字位置猜测未知 ID 的含义，避免把证据误挂到另一篇文档。
                id_error = f"未知evidence_doc_id：{evidence_doc_id}；未挂接召回证据"
                error = f"{error}；{id_error}" if error else id_error
            evidence_doc_id = resolved
        row = {
            "id": cid, "text": claim_text, "label": label,
            # 给 claim 打启发式分类 (概念/规则/系统操作/帮助/其他), 供报告表格展示。
            # 与 retrieved_context.category 同一套 _CHUNK_CAT_PATTERNS, 口径统一。
            "category": _classify_chunk("", claim_text),
            # 严格性: 规则条款(2.2)/操作路径(3.1)/前提步骤(3.2)。模型标记优先。
            # 保留逐条风险标记；总支持率不足35%时，严格类不支持才使忠实度判为-1。
            "strict": _claim_strict(claim_text, llm_strict),
            "evidence_doc_id": evidence_doc_id,
            "evidence_span": evidence_span or "",
        }
        if error:
            row["error"] = error
        return row

    def _entail_one(cid, claim_text):
        """逐条蕴含（兜底路径，逻辑与合并前一致）。返回 (claim 行, raw 记录)。"""
        prompt = _render(FAITHFULNESS_ENTAIL_PROMPT, {
            "CONTEXT": ctx_text, "CLAIM": claim_text,
            "LINK_VALIDATION": "",
        })
        try:
            ed, em, ems, eraw = _call_judge(client, prompt)
            used_model_box["model"] = em
            llm_strict = ed.get("strict")
            llm_strict = bool(llm_strict) if isinstance(llm_strict, bool) else None
            return _claim_row(cid, claim_text, str(ed.get("label") or "").strip(),
                              ed.get("evidence_doc_id"),
                              str(ed.get("evidence_span") or ""), llm_strict), \
                {"stage": f"entail:{cid}", "prompt": prompt, "raw": eraw,
                 "model": em, "latency_ms": ems}
        except Exception as e:  # noqa: BLE001 —— 单 claim 失败标 unknown，继续
            return _claim_row(cid, claim_text, "unknown", None, "",
                              error=f"{type(e).__name__}: {e}"), \
                {"stage": f"entail:{cid}", "prompt": prompt, "raw": None,
                 "model": None, "latency_ms": 0, "error": f"{type(e).__name__}: {e}"}

    t_entail = time.time()
    claim_labels = [None] * len(claims)

    # ── 批量口径：CONTEXT 只注入一次，1 次调用判完 K 条 claim ──
    # 收益两张：调用数 K→1；且 CONTEXT 不再重复 K 遍，输入 token 大幅下降。
    claims_text = "\n".join(
        f"[{_claim_id(i, c)}] {str(c.get('text') or '')}" for i, c in enumerate(claims)
    )
    batch_prompt = _render(FAITHFULNESS_ENTAIL_BATCH_PROMPT, {
        "CONTEXT": ctx_text, "CLAIMS": claims_text, "LINK_VALIDATION": "",
    })
    batch_by_id = {}
    try:
        batch_data, batch_model, batch_ms, batch_raw = _call_judge(client, batch_prompt)
        used_model_box["model"] = batch_model
        raw_outputs.append({"stage": "entail:batch", "prompt": batch_prompt,
                            "raw": batch_raw, "model": batch_model, "latency_ms": batch_ms})
        for item in (batch_data.get("claims") or []):
            if not isinstance(item, dict):
                continue
            bid = str(item.get("claim_id") or "").strip()
            if bid and bid not in batch_by_id:
                batch_by_id[bid] = item
    except Exception as e:  # noqa: BLE001 —— 整批失败不致命，落到逐条兜底
        raw_outputs.append({"stage": "entail:batch", "prompt": batch_prompt,
                            "raw": None, "model": None, "latency_ms": 0,
                            "error": f"{type(e).__name__}: {e}"})

    for i, c in enumerate(claims):
        item = batch_by_id.get(_claim_id(i, c))
        if item is None:
            continue
        item_strict = item.get("strict")
        item_strict = bool(item_strict) if isinstance(item_strict, bool) else None
        claim_labels[i] = _claim_row(
            _claim_id(i, c), str(c.get("text") or ""),
            str(item.get("label") or "").strip(),
            item.get("evidence_doc_id"), str(item.get("evidence_span") or ""),
            item_strict,
        )

    # ── 逐条兜底：只补判批量没覆盖到的 claim，仍走并发（保序返回）──
    pending = [i for i, row in enumerate(claim_labels) if row is None]

    def _entail_worker(pos, i):
        return _entail_one(_claim_id(i, claims[i]), str(claims[i].get("text") or ""))

    if pending:
        rows = _map_concurrent(_entail_worker, pending)
        for i, (row, raw_rec) in zip(pending, rows):
            claim_labels[i] = row
            raw_outputs.append(raw_rec)
        batch_mode = "per_claim" if len(pending) == len(claims) else "batch+fallback"
    else:
        batch_mode = "batch"

    # latency 记墙钟（Step1 切 claim + Step2 蕴含），反映真实耗时而非调用数累加
    total_ms = claim_ms + int((time.time() - t_entail) * 1000)
    used_model = used_model_box["model"]

    # Step3 聚合
    n = len(claim_labels)
    supported = sum(1 for cl in claim_labels if cl["label"] == "支持")
    partial = sum(1 for cl in claim_labels if cl["label"] == "部分支持")
    unsupported = sum(1 for cl in claim_labels if cl["label"] == "不支持")
    # 严格类别的不支持（无中生有）: 规则条款(2.2)/操作路径(3.1)/前提步骤(3.2) 类 claim
    supported_rate = supported / n
    unsupported_rate = unsupported / n
    strict_unsupported = [
        cl for cl in claim_labels
        if cl["label"] == "不支持" and cl.get("strict")
    ]

    # v2.5：先按未舍入的完全支持比例判定是否达标。
    # 部分支持不折算为支持；逐条不支持与严格性标记仍保留，供报告排查。
    # 支持率不足35%时，沿用严格类不支持判-1、其余判0的规则。
    if supported_rate >= FAITHFULNESS_PASS_THRESHOLD:
        score, label = 1, "faithful"
    elif strict_unsupported:
        score, label = -1, "unfaithful"
    else:
        score, label = 0, "partial"

    # 置信度：以蕴含比例档为基，相似度维按三态调整
    rate_conf = _rate_bucket(supported_rate)
    sim_status, sim_conf, mean_sim, per_claim_sims = _evidence_sim_confidence(
        embed_client, claim_labels, ctx_by_id
    )
    if sim_status == "available":
        # 两维交叉验证：min(蕴含档, 相似度档)。均值定档，个别离群 claim 归 §B.8 诊断
        confidence = _min_confidence([rate_conf, sim_conf])
        sim_note = f"mean_evidence_sim={mean_sim:.3f}，相似度档 {sim_conf}"
    elif sim_status == "no_evidence":
        # 无证据可交叉验证（幻觉强信号）：不弃权也不升高，蕴含档封顶 mid
        confidence = _cap_confidence(rate_conf, "mid")
        sim_note = "无可挂证据的 claim，相似度维无法交叉验证，置信封顶 mid"
    else:  # unavailable：环境缺失，相似度维弃权，退化单维（不因无信息压低）
        confidence = rate_conf
        sim_note = "embedding 未配置/调用失败，相似度维弃权，置信=单维蕴含档"

    # per-claim 相似度回填进 claim_labels（供人审逐条看），并算 §B.8 诊断数据
    sim_by_claim = {p["claim_id"]: p["sim"] for p in per_claim_sims}
    for cl in claim_labels:
        cl["evidence_sim"] = sim_by_claim.get(cl["id"])
        # 把 evidence_doc_id 指向的 chunk 全文回填进 claim，人审无需再回查召回列表
        evid = cl.get("evidence_doc_id")
        doc = ctx_by_id.get(evid) if evid else None
        cl["evidence_doc_content"] = (doc or {}).get("content") or ""
        cl["evidence_doc_title"] = (doc or {}).get("title") or ""
        cl["evidence_doc_url"] = (doc or {}).get("url") or ""
    # 孤证：supported claims 的 evidence 是否集中在单一 doc（§B.8 判据之一，评估器产数据不判定）
    supported_doc_ids = [
        cl.get("evidence_doc_id") for cl in claim_labels
        if cl["label"] in ("支持", "部分支持") and cl.get("evidence_doc_id")
    ]
    distinct_evidence_docs = len(set(supported_doc_ids))
    single_doc_evidence = distinct_evidence_docs == 1 and len(supported_doc_ids) >= 2

    strict_claims = [cl for cl in claim_labels if cl.get("strict")]
    strict_unsupported_ids = [cl["id"] for cl in strict_unsupported]
    reasoning = (
        f"claims={n} 支持{supported}/部分{partial}/不支持{unsupported}"
        f"（其中严格类{len(strict_claims)}条，严格类不支持{len(strict_unsupported)}条"
        f"{('：' + ','.join(strict_unsupported_ids)) if strict_unsupported_ids else ''}），"
        f"supported_rate={supported_rate:.4f} unsupported_rate={unsupported_rate:.4f}。"
        f"评分规则：支持率≥{FAITHFULNESS_PASS_THRESHOLD * 100:g}%优先判1，"
        f"未达标且存在严格类不支持判-1，其余判0。"
        f"置信={confidence}（蕴含档 {rate_conf}；{sim_note}）"
    )
    return _grader_result(
        "faithfulness", score, label, confidence, reasoning,
        evidence=claim_labels, model=used_model, latency_ms=total_ms,
        extra={
            "supported_rate": round(supported_rate, 4),
            "partial_rate": round(partial / n, 4),
            "unsupported_rate": round(unsupported_rate, 4),
            "strict_claim_count": len(strict_claims),
            "strict_unsupported_count": len(strict_unsupported),
            "strict_unsupported_ids": strict_unsupported_ids,
            "has_link_validation": bool(link_validation),
            "sim_dim": sim_status,
            "mean_evidence_sim": (None if mean_sim is None else round(mean_sim, 4)),
            "per_claim_sims": per_claim_sims,        # §B.8 逐 claim 离群检测数据源
            "distinct_evidence_docs": distinct_evidence_docs,
            "single_doc_evidence": single_doc_evidence,  # §B.8 孤证信号
            "claims": claim_labels,
            # 判定走的是哪条路：batch（1 次判完）/ batch+fallback（批量成功但有漏判，逐条补齐）
            # / per_claim（整批失败，完全回退到合并前的逐条口径）
            "batch_mode": batch_mode,
            # raw_outputs 顺序：split_claims → entail:batch →（若有）逐条兜底 entail:c*
            "raw_outputs": raw_outputs,
        },
    )


def _evidence_sim_confidence(embed_client, claim_labels, ctx_by_id):
    """evidence 相似度维：区分「算出分 / 环境缺失 / 无证据可算」三态。

    对每个「支持/部分支持且挂了 evidence_doc_id」的 claim，算 claim.text 与其
    evidence 召回篇 content 的余弦相似度；取均值定档（置信度用均值，避免单点
    切分/embedding 噪声放大成否决）。逐 claim 相似度分单独返回，供 §B.8 诊断层
    抓「个别硬凑证据的 claim」离群点——离群检测归诊断，置信度维持稳健。

    返回 (status, sim_conf, mean_sim, per_claim_sims)：
      status="available"    真算出相似度 → sim_conf=均值档, mean_sim=均值
      status="unavailable"  embedding 未配置/调用失败 → 相似度维弃权，退化单维
      status="no_evidence"  无任何可算 pair（claim 全判不支持/未挂证据）→ 幻觉强信号
      per_claim_sims：[{claim_id, evidence_doc_id, sim}]，仅 available 时非空
    """
    if not embed_client.is_configured():
        return "unavailable", None, None, []
    pairs = []  # (claim_id, claim_text, evidence_doc_id, evidence_content)
    for cl in claim_labels:
        if cl["label"] in ("支持", "部分支持") and cl.get("evidence_doc_id"):
            doc = ctx_by_id.get(cl["evidence_doc_id"])
            if doc and doc.get("content"):
                pairs.append((cl["id"], cl["text"], cl["evidence_doc_id"], doc["content"]))
    if not pairs:
        return "no_evidence", None, None, []
    texts = [p[1] for p in pairs] + [p[3] for p in pairs]
    vecs = embed_client.embed_texts(texts)
    if not vecs or len(vecs) != len(texts):
        return "unavailable", None, None, []  # 调用失败同「环境缺失」，弃权
    half = len(pairs)
    per_claim_sims = []
    sims = []
    for i in range(half):
        sim = cosine_similarity(vecs[i], vecs[half + i])
        sims.append(sim)
        per_claim_sims.append({
            "claim_id": pairs[i][0],
            "evidence_doc_id": pairs[i][2],
            "sim": round(sim, 4),
        })
    mean_sim = sum(sims) / len(sims)
    return "available", _sim_bucket(mean_sim), mean_sim, per_claim_sims


def _cap_confidence(conf, ceiling):
    """把置信档封顶到 ceiling（不高于 ceiling）。"""
    if CONF_RANK.get(conf, 1) <= CONF_RANK.get(ceiling, 1):
        return conf
    return ceiling


# ============================================================================
# Grader 6：context_relevance（检索性能·诊断·LabelModel，1 call 批量逐篇，默认高置信）
# ============================================================================

def _run_context_relevance(client, query, context):
    if not context:
        return _grader_result(
            "context_relevance", None, "no_context", "high",
            "无召回上下文，诊断跳过",
            extra={"per_doc_labels": []},
        )
    used_model_box = {"model": None}
    raw_lock = threading.Lock()
    raw_by_idx = {}

    def _relevance_worker(i, c):
        prompt = _render(CONTEXT_RELEVANCE_PROMPT, {
            "QUERY": str(query), "DOC": c["content"],
        })
        try:
            data, model, latency_ms, raw = _call_judge(client, prompt)
            used_model_box["model"] = model
            with raw_lock:
                raw_by_idx[i] = {"stage": f"relevance:{c['doc_id']}", "prompt": prompt,
                                 "raw": raw, "model": model, "latency_ms": latency_ms}
            label = str(data.get("label") or "").strip()
        except Exception as e:  # noqa: BLE001 —— 单篇失败标 unknown，诊断继续
            with raw_lock:
                raw_by_idx[i] = {"stage": f"relevance:{c['doc_id']}", "prompt": prompt,
                                 "raw": None, "model": None, "latency_ms": 0,
                                 "error": f"{type(e).__name__}: {e}"}
            label = "unknown"
        return {"doc_id": c["doc_id"], "label": label, "rank": c["rank"]}

    t0 = time.time()
    used_model = None
    raw_outputs = []
    labels_by_doc = {}
    known_ids = {doc["doc_id"] for doc in context}

    # ── 批量口径：1 次调用判完 N 篇（原为 N 次逐篇）──
    # context_relevance 是诊断项（score=None，不参与 overall），合并只影响诊断标签本身。
    batch_prompt = _render(CONTEXT_RELEVANCE_BATCH_PROMPT, {
        "QUERY": str(query), "DOCS": _format_context(context),
    })
    try:
        batch_data, batch_model, batch_ms, batch_raw = _call_judge(client, batch_prompt)
        used_model = batch_model
        raw_outputs.append({"stage": "relevance:batch", "prompt": batch_prompt,
                            "raw": batch_raw, "model": batch_model, "latency_ms": batch_ms})
        for item in (batch_data.get("docs") or []):
            if not isinstance(item, dict):
                continue
            did = _match_doc_id(item.get("doc_id"), known_ids)
            if did and did not in labels_by_doc:
                labels_by_doc[did] = str(item.get("label") or "").strip()
    except Exception as e:  # noqa: BLE001 —— 批量失败不致命，落到逐篇兜底
        raw_outputs.append({"stage": "relevance:batch", "prompt": batch_prompt,
                            "raw": None, "model": None, "latency_ms": 0,
                            "error": f"{type(e).__name__}: {e}"})

    # ── 逐篇兜底：批量失败 / 模型漏篇 / doc_id 对不上时，只补判缺的那几篇 ──
    # 兜底路径与合并前完全一致（含单篇失败的 unknown 语义），所以最坏情况耗时不低于改造前。
    missing = [c for c in context if c["doc_id"] not in labels_by_doc]
    if missing:
        fallback_rows = _map_concurrent(_relevance_worker, missing)
        if used_model_box["model"]:
            used_model = used_model_box["model"]
        for c, row in zip(missing, fallback_rows):
            labels_by_doc[c["doc_id"]] = row["label"]
        raw_outputs.extend(raw_by_idx[i] for i in range(len(missing)) if i in raw_by_idx)
        batch_mode = "per_doc" if len(missing) == len(context) else "batch+fallback"
    else:
        batch_mode = "batch"

    # 输出按 context 原序（rank 有意义），与合并前一致
    per_doc_labels = [
        {"doc_id": c["doc_id"], "label": labels_by_doc.get(c["doc_id"], "unknown"),
         "rank": c["rank"]}
        for c in context
    ]
    total_ms = int((time.time() - t0) * 1000)
    relevant = sum(1 for d in per_doc_labels if d["label"] == "相关")
    irrelevant = sum(1 for d in per_doc_labels if d["label"] == "不相关")
    reasoning = f"召回 {len(context)} 篇，相关{relevant}/不相关{irrelevant}"
    return _grader_result(
        "context_relevance", None, "diagnostic", "high", reasoning,
        model=used_model, latency_ms=total_ms,
        extra={"per_doc_labels": per_doc_labels, "raw_outputs": raw_outputs,
               "batch_mode": batch_mode},
    )


# ============================================================================
# per-case 合成：Gate 校验 + 表达体验（实现设计 §5.1）
# ============================================================================

def _compose_overall(per_grader, no_context_degraded=False):
    """由已跑 grader 的 score 合成 overall + label。

    规则（v2 评分标准；Gate 四项 / Score 一项 / 诊断不参与）：
      任一 Gate == null           → overall=null（grader_failed，进人工）
      任一 Gate == -1             → overall=-1  （忠实度未达标且有严格类不支持，或链接全失效）
      任一 Gate == 0              → overall=0   （对应维度未达标）
      structure_ux.score == 0     → overall=0   （表达待优化；v2 structure 最低 0，不再 -1）
      否则                        → overall=1   （通过）
    smoke 模式无 Score 项时，Gate 全过即 overall=1（无 Score 视为达标）。

    降级模式（no_context_degraded=True）：
      faithfulness 的 no_context（score=null 且 label=="no_context"）不当作 Gate
      失败，从合成里剔除。其余三项正常合成，context_status 区分无召回与输入格式未识别。
    """
    gate_scores = {
        g: per_grader[g]["score"]
        for g in GATE_GRADERS if g in per_grader
    }
    # 降级模式：把 no_context 的 faithfulness 从合成里剔除
    if no_context_degraded and "faithfulness" in per_grader:
        fai = per_grader["faithfulness"]
        if fai.get("score") is None and str(fai.get("label") or "") == "no_context":
            gate_scores.pop("faithfulness", None)
    # Gate 判定缺失（LLM 异常/缺召回）→ grader_failed
    failed = [g for g, s in gate_scores.items() if s is None]
    if failed:
        return None, "grader_failed", f"Gate 判定失败：{','.join(failed)}"
    # 合成时沿用已计算的门槛项分数
    rejected = [g for g, s in gate_scores.items() if s == -1]
    if rejected:
        prefix = "[降级] " if no_context_degraded else ""
        return -1, "reject", f"{prefix}Gate -1：{','.join(rejected)}"
    # 未包含必答点 / 答非所问 → 0
    zeroed = [g for g, s in gate_scores.items() if s == 0]
    if zeroed:
        prefix = "[降级] " if no_context_degraded else ""
        return 0, "acceptable", f"{prefix}Gate 0（未达标）：{','.join(zeroed)}"
    # Score 项
    if "structure_ux" in per_grader:
        sux = per_grader["structure_ux"]["score"]
        if sux is None:
            # Score 判定失败：不否决（不同于 Gate），保守压到 0
            prefix = "[降级] " if no_context_degraded else ""
            return 0, "acceptable", f"{prefix}Gate 全过；表达体验判定失败，保守判可接受"
        if sux == 0:
            prefix = "[降级] " if no_context_degraded else ""
            return 0, "acceptable", f"{prefix}Gate 全过，表达体验低于 3 分"
    prefix = "[降级] " if no_context_degraded else ""
    suffix = "，表达体验达标" if "structure_ux" in per_grader else ""
    return 1, "pass", f"{prefix}Gate 全过{suffix}"


_OVERALL_SCORE = {1: 1.0, 0: 0.0, -1: -1.0, None: None}


# ============================================================================
# 评估器入口
# ============================================================================

class EvaluatorCalculator:
    """知识库问答质量评估器（7 grader 版）。

    执行流程（实现设计 §3）：
      1. 抽字段 Q / A / retrieved_context（+ 透传字段）
      2. 缺 Q 或缺 A → invalid 早退
      3. 归一化 retrieved_context（补 doc_id/rank，丢空 content）
      4. 按 eval_mode 选跑哪些 grader
      5. 逐 grader 打分（各自 try/except 兜底），核心 4 grader 合并为 1 次调用，其余按序全跑不早退
      6. _compose_overall 合成 overall + label
      7. 组装返回契约
    """

    def __init__(self):
        self.llm = ModelGatewayClient(JUDGE_MODELS)
        self.embed = EmbeddingClient()

    def evaluate(self, data_item):
        extra = data_item.get("extra") or {}
        if isinstance(extra, str):
            try:
                extra = json.loads(extra)
            except (json.JSONDecodeError, ValueError):
                extra = {}
        if not isinstance(extra, dict):
            extra = {}
        trigger_erp = str(extra.get("triggerErp") or DEFAULT_TRIGGER).strip() or DEFAULT_TRIGGER
        self.llm.trigger_erp = trigger_erp
        self.embed.trigger_erp = trigger_erp

        # 字段别名: 兼容 goldenset 契约(Q/A/retrieved_context) 与离线数据集(query/answer/context)
        question = data_item.get("Q") or data_item.get("query") or data_item.get("question") or ""
        answer = data_item.get("A") or data_item.get("answer") or data_item.get("response") or ""
        eval_mode = str(data_item.get("eval_mode") or DEFAULT_EVAL_MODE).strip().lower()
        if eval_mode not in EVAL_MODE_GRADERS:
            eval_mode = DEFAULT_EVAL_MODE

        # 透传字段（评估器不消费，供指标层 Meta Eval）
        # 除 goldenset 契约字段外, 还带上离线数据集自带的诊断字段, 方便指标层做归因/切片。
        annotation = {
            "Q": str(question) if question is not None else "",
            "A": str(answer) if answer is not None else "",
            "trace_id": str(data_item.get("trace_id") or data_item.get("traceId") or ""),
            "group_id": str(data_item.get("group_id") or data_item.get("groupId") or ""),
            "pin": str(data_item.get("pin") or ""),
            "user": str(data_item.get("user") or ""),
            "human_overall": _first_value(data_item, "human_overall", "humanOverall"),
            "human_correctness": str(
                data_item.get("human_correctness") or data_item.get("humanCorrectness") or ""
            ),
            "eval_mode": eval_mode,
        }
        # 离线数据集字段(可选, 有则透传, 缺则不出现在结果里避免噪音)
        for k in ("llm_model", "agent_id", "dt", "create_time", "context_id",
                  "llm_cost", "request_cost", "business_flag", "business_confidence",
                  "business_reason", "ext_map"):
            v = data_item.get(k)
            if v not in (None, "", "-"):
                annotation[k] = v
        # query 意图三字段：恒定输出（缺值给空串），不随数据集缺列而消失。
        # 下游指标层「下载 excel」要按这三列取值，键必须稳定存在才能逐列对账。
        for k in ("intent_flag", "intent_confidence", "intent_reason"):
            v = data_item.get(k)
            annotation[k] = "" if v in (None, "", "-") else v
        # 意图识别：数据集已带期望意图与线上模型识别结果，直接透传；两者都有值时给出是否一致。
        gold_intent = str(_first_value(
            data_item, "query_intent_recognition", "queryIntentRecognition") or "").strip()
        llm_intent = str(_first_value(
            data_item, "llm_intent_label", "llmIntentLabel") or "").strip()
        annotation["query_intent_recognition"] = gold_intent
        annotation["llm_intent_label"] = llm_intent
        annotation["intent_consistent"] = (
            "" if not gold_intent or not llm_intent else gold_intent == llm_intent
        )

        # ---------- invalid 早退 ----------
        if not question or not str(question).strip():
            return self._invalid("数据集缺 Q 字段", annotation)
        if not answer or not str(answer).strip():
            return self._invalid("数据集缺 A 字段", annotation)

        context, context_source, context_status = _resolve_case_context(data_item)
        annotation["context_source"] = context_source
        annotation["context_status"] = context_status
        # 降级检测：数据集无 retrieved_context 时，faithfulness/context_relevance/
        # context_consistency 会返回 no_context；合成阶段跳过 faithfulness，避免整条
        # case 因数据集属性被判为 grader_failed（对 goldenset Meta Eval 场景刚需）。
        no_context_degraded = not context
        graders_to_run = EVAL_MODE_GRADERS[eval_mode]

        # ---------- 逐 grader 打分（按序全跑，不早退） ----------
        per_grader = {}
        # 链接验证结果（可选字段）: 有则 link_validity 按结果评分, 且 faithfulness 蕴含
        # 判定时注入验证上下文, 操作路径类(严格) claim 与召回文档/验证结果严格比对
        link_validation = _parse_link_validation(data_item)
        # 核心 4 grader 合并成 1 次模型调用（仅当全部都要跑时生效；smoke 模式只跑部分，仍走单项）
        core_merged = {"intent_match", "answer_completeness", "structure_ux", "context_consistency"}
        try:
            if "link_validity" in graders_to_run:
                per_grader["link_validity"] = _run_link_validity(answer, link_validation)
            if core_merged.issubset(set(graders_to_run)):
                per_grader.update(_run_core_graders(self.llm, question, answer, context))
            else:
                if "intent_match" in graders_to_run:
                    per_grader["intent_match"] = _run_intent_match(self.llm, question, answer)
                if "answer_completeness" in graders_to_run:
                    per_grader["answer_completeness"] = _run_answer_completeness(
                        self.llm, question, answer)
                if "structure_ux" in graders_to_run:
                    per_grader["structure_ux"] = _run_structure_ux(self.llm, answer)
                if "context_consistency" in graders_to_run:
                    per_grader["context_consistency"] = _run_context_consistency(
                        self.llm, question, context)
            if "faithfulness" in graders_to_run:
                per_grader["faithfulness"] = _run_faithfulness(
                    self.llm, self.embed, answer, context, link_validation)
            if "context_relevance" in graders_to_run:
                per_grader["context_relevance"] = _run_context_relevance(self.llm, question, context)
        except Exception as e:  # noqa: BLE001 —— grader 链路整体异常
            return {
                "success": False, "score": 0.0, "label": "error",
                "overall": None, "aggregate_confidence": "low", "confidence": 0.0,
                "reason": f"grader 链路失败：{type(e).__name__}: {e}",
                "per_grader": per_grader, **annotation,
            }

        # ---------- 合成 overall ----------
        overall, label, compose_note = _compose_overall(per_grader, no_context_degraded=no_context_degraded)

        # ---------- 置信度汇聚（一期占位，二期再启用）----------
        # 一期把 aggregate_confidence 固定为 "pending"：
        #   - 设计文档 §6.5 定义 3 个主观 grader（intent_match / answer_completeness /
        #     structure_ux）的置信度来自 "k 次采样一致性"（temp>0 采 k 次看 label 分歧），
        #     属二期方案（§7.8）；一期尚未实现该采样，这 3 项在代码里硬编码为 mid。
        #   - 木桶取低下 aggregate_confidence 恒为 mid（或被 faithfulness 拉到 low），
        #     没有任何 case 能到 high，"高置信优质率" 指标恒为 0/0，无诊断价值。
        #   - 设计文档 §1.1 原则 4 明令禁止让 LLM 自报置信度（架空分级人审），因此
        #     不能靠 grader prompt 输出 confidence 字段绕过。
        #   - 二期启用采样后，把下方 conf_sources / aggregate_confidence 恢复即可，
        #     kb-metrics / snapshot / result_info 消费点无需改。
        # 结构保留：aggregate_confidence 字段和 confidence 数值继续出，只是值为占位。
        aggregate_confidence = "pending"

        # -- 二期恢复：（对齐设计文档 §6.5 采样置信度）
        # def _grader_contributes_to_conf(g):
        #     gr = per_grader.get(g)
        #     if not gr or not gr.get("confidence"):
        #         return False
        #     if no_context_degraded and g == "faithfulness" \
        #             and gr.get("score") is None and str(gr.get("label") or "") == "no_context":
        #         return False
        #     return True
        # conf_sources = [
        #     per_grader[g]["confidence"]
        #     for g in (GATE_GRADERS + SCORE_GRADERS)
        #     if _grader_contributes_to_conf(g)
        # ]
        # aggregate_confidence = _min_confidence(conf_sources)

        # ---------- 诊断数据源提取 ----------
        per_doc_labels = []
        if "context_relevance" in per_grader:
            per_doc_labels = per_grader["context_relevance"].get("per_doc_labels", [])
        faithfulness_claims = []
        if "faithfulness" in per_grader:
            # 顶层只留指标层 §B.9 可追溯率要的字段，避免与 per_grader.faithfulness.claims
            # 全量重复撑大 output.json（5MB 上限，见执行架构约束）
            faithfulness_claims = [
                {"id": cl.get("id"), "label": cl.get("label"),
                 "evidence_doc_id": cl.get("evidence_doc_id")}
                for cl in per_grader["faithfulness"].get("claims", [])
            ]

        # ---------- reason 摘要 ----------
        _GRADER_CN = {
            "faithfulness": "忠实度",
            "intent_match": "意图匹配",
            "answer_completeness": "完整性",
            "link_validity": "链接有效性",
            "structure_ux": "表达体验",
            "context_relevance": "召回相关性",
            "context_consistency": "召回一致性",
        }
        reason_parts = []
        if context_status == "unrecognized":
            reason_parts.append("召回字段非空但未解析到证据，已跳过忠实度，请核查输入格式")
        for g in graders_to_run:
            gr = per_grader.get(g)
            if not gr:
                continue
            cn = _GRADER_CN.get(g, g)
            score_txt = gr["score"]
            if score_txt is None:
                score_txt = {"no_context": "跳过", "diagnostic": "仅诊断"}.get(gr["label"], "失败")
            part = f"{cn} {score_txt}({gr['label']})"
            # 异常/失败时带上具体原因，避免排查时看不到根因
            if gr['score'] is None and gr.get('reasoning'):
                reason_snippet = gr['reasoning'].replace("\n", " ")[:120]
                part += f" | 原因：{reason_snippet}"
            reason_parts.append(part)
        reason_parts.append(f"[合成结论] {compose_note}")

        result = {
            "success": overall == 1,
            "score": _OVERALL_SCORE.get(overall),
            "label": label,
            "overall": overall,
            "aggregate_confidence": aggregate_confidence,
            "confidence": CONFIDENCE_SCORE.get(aggregate_confidence, 0.0),
            "reason": " | ".join(reason_parts),
            "per_grader": per_grader,
            "per_doc_labels": per_doc_labels,
            "faithfulness_claims": faithfulness_claims,
            # 归一化后的召回原文（含 doc_id / title / rank / content 全文），
            # 供报告端直接渲染「参考原始 chunk」而无需再回查数据集
            "retrieved_context": context,
            "grader_models": {g: per_grader[g]["meta"].get("model_version") for g in per_grader},
            "eval_mode_actual": "no_context_degraded" if no_context_degraded else "full",
            **annotation,
        }

        # Meta Eval 对照位（数据集自带人工标注时）
        human_overall = annotation["human_overall"]
        if overall is not None and human_overall is not None and not isinstance(human_overall, bool):
            try:
                hv = float(human_overall)
                if hv in (-1, 0, 1):
                    result["human_overall"] = int(hv)
                    result["overall_matches_human"] = (overall == hv)
            except (TypeError, ValueError, OverflowError):
                pass

        return result

    @staticmethod
    def _invalid(reason, annotation):
        return {
            "success": False, "score": 0.0, "label": "invalid",
            "overall": None, "aggregate_confidence": "low", "confidence": 0.0,
            "reason": reason, "per_grader": {}, **annotation,
        }
