# 知识库问答自动评测 v2.5

[查看五项评分与题型说明](https://xielizheng.github.io/knowledge-eval/scoring-v2.5/) · [评估器](evaluator.py) · [指标集](indicator.py) · [离线测试](test_scoring.py)

在 Python 3.10 或更高版本中使用。两个脚本都能独立接入对应的平台入口。公开版保留 35% 的忠实度门槛、新版检索资料解析和合并评审逻辑。服务地址、密钥、模型名和存储位置由运行环境提供。示例使用虚构数据。

| 要调整的内容 | 在哪里改 |
| --- | --- |
| 完全支持比例的门槛和判分顺序 | `evaluator.py` 中的 `FAITHFULNESS_PASS_THRESHOLD` 和 `_run_faithfulness` |
| 不同题型的必答条件 | `KB_QUERY_TYPE_REQUIRED_GROUPS` 和 `_build_answer_completeness`。同时检查合并和单项评审提示词 |
| 五项如何合成总分 | `_compose_overall` |
| 整批指标的分母、计算、图表和导出 | `indicator.py` 中的 `IndicatorCalculator.calculate`、`_render_report_html_impl` 和 `_build_csv_*` |

## 先做离线验证

把三个 Python 文件放在同一目录。安装依赖后，下列测试只用模拟数据，不会访问模型或上传报告。

```sh
python3 -m pip install requests
python3 -m unittest -v test_scoring
python3 indicator.py
```

## 接入模型

请在导入评估器前，通过运行环境或平台的密钥配置功能设置以下变量。不要把真实配置或评测数据提交到这个公开仓库。

| 变量 | 作用 |
| --- | --- |
| `KB_LLM_BASE_URL` | 必填。模型服务根地址，脚本追加 `/v1/chat/completions` |
| `KB_LLM_API_KEY` | 必填。当前模型服务的访问密钥，通过 Bearer 认证 |
| `KB_JUDGE_MODELS` | 必填。评审模型名，多个模型按调用顺序以英文逗号分隔 |
| `KB_LLM_MIN_INTERVAL_MS` | 可选。请求间隔，默认 250 毫秒 |
| `KB_TRIGGER_HEADER` 与 `KB_TRIGGER_ID` | 仅当网关要求额外调用标识时设置。样本的 `extra.triggerErp` 可覆盖默认标识 |
| `KB_EMBEDDING_BASE_URL`、`KB_EMBEDDING_MODEL`、`KB_EMBEDDING_API_KEY` | 可选。相似度服务使用独立配置，脚本追加 `/v1/embeddings`。无地址或无模型名时跳过相似度，不改变支持率的判分规则 |

若想复现旧环境的模型判断，请使用相同的模型、服务和评审参数。公开版使用通用的评审角色描述。固定各维度判断时，分数组合逻辑与配套版本一致。

## 从一题生成本地报告

配置完成后，在同一目录运行下面的示例。问题、答案和检索资料会发给已配置的模型服务。请仅使用有权处理的数据。把输出保存在本地，避免把真实报告放在公开网页目录内。

```python
from pathlib import Path
from evaluator import EvaluatorCalculator
from indicator import IndicatorCalculator, _render_report_html

sample = {
    "Q": "演示系统的申请入口在哪里？",
    "A": "申请人可从工作台的申请菜单进入。",
    "retrieved_context": [
        {"doc_id": "demo-1", "content": "申请人可从工作台的申请菜单进入。"}
    ],
}
record = EvaluatorCalculator().evaluate(sample)
print("本题总分", record["overall"])
items = [{"resultId": 1, "evaluatorResult": {"kb": {"result": record}}}]
result = IndicatorCalculator().calculate(items)
report = result["report"]
output = Path.home() / "kb-eval-demo.html"
output.write_text(_render_report_html(report, report["snapshot"]["rows"]), encoding="utf-8")
print(output)
```

没有模型配置时，依赖模型的评审无法完成。指标集仍可离线处理已有的评审结果。若需要评多题，把每题的记录按上述结构依次加入 `items`，使用不同的 `resultId`。

## 可选的报告上传

默认不上传。仅当运行环境同时设置了 `KB_OSS_UPLOAD_URL` 和 `KB_OSS_BUCKET` 时，指标集才会把一份 HTML 和三份 CSV 发给指定服务。文件可能包含问答、用户标识、检索资料和模型判断，请确保存储访问权限合适。服务需接受带有 `file`、`bucketName` 和 `key` 的表单，并返回包含 `success` 和 `fileUrl` 的 JSON。可选设置 `KB_OSS_KEY_PREFIX` 指定存储路径前缀，`KB_OSS_VIEW_PREFIX` 为返回地址添加查看前缀。

## 迭代时保持版本一致

修改评分口径时同步更新 `PROMPT_VERSION`、边界测试和页面示例，保留旧版本供回看。指标集只汇总评估器已经给出的得分。要比较两个阈值的影响，先固定同一批判断结果，再分别重算，避免混入模型判断变化。
