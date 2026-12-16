"""Offline checks for the public v2.5 evaluator and indicator."""
import itertools
import json
import unittest
from unittest.mock import Mock, patch

import evaluator as ev
import indicator as ind


def reply(data):
    return json.dumps(data, ensure_ascii=False), "mock-model"


class ScoringTests(unittest.TestCase):
    def setUp(self):
        guard = patch.object(ev.requests, "post", side_effect=AssertionError("Unexpected HTTP"))
        self.http = guard.start()
        self.addCleanup(guard.stop)
        self.addCleanup(self.http.assert_not_called)

    def test_threshold_and_strict_claims(self):
        for yes, total, label, strict, expected in [
            (7, 20, "不支持", True, 1),
            (6, 20, "不支持", True, -1),
            (6, 20, "不支持", False, 0),
            (6, 20, "部分支持", True, 0),
        ]:
            with self.subTest(yes=yes, label=label, strict=strict):
                claims = [{"id": str(i), "text": "演示"} for i in range(total)]
                checks = [{"claim_id": str(i), "label": "支持" if i < yes else label,
                           "strict": strict} for i in range(total)]
                model, embed = Mock(), Mock()
                embed.is_configured.return_value = False
                model.complete.side_effect = [reply({"claims": claims}), reply({"claims": checks})]
                result = ev._run_faithfulness(model, embed, "演示", [{"doc_id":"d", "content":"演示"}])
                self.assertEqual(result["score"], expected)
                self.assertEqual(result["meta"]["pass_threshold"], 0.35)

    def test_all_five_score_combinations(self):
        keys = ["faithfulness", "intent_match", "answer_completeness", "link_validity", "structure_ux"]
        for scores in itertools.product([-1, 0, 1], [0, 1], [0, 1], [-1, 0, 1], [0, 1]):
            graded = {key: {"score": score} for key, score in zip(keys, scores)}
            self.assertEqual(ev._compose_overall(graded)[0], min(scores))

    def test_incomplete_or_missing_evidence(self):
        graded = {g: {"score": 1} for g in ev.GATE_GRADERS + ev.SCORE_GRADERS}
        graded["faithfulness"] = {"score": None, "label": "no_context"}
        self.assertEqual(ev._compose_overall(graded, no_context_degraded=True)[0], 1)
        self.assertIsNone(ev._compose_overall(graded)[0])
        graded["link_validity"] = {"score": -1}
        self.assertIsNone(ev._compose_overall(graded)[0])
        graded["link_validity"] = {"score": 1}
        graded["structure_ux"] = {"score": None}
        self.assertEqual(ev._compose_overall(graded, no_context_degraded=True)[0], 0)

    def test_question_types(self):
        for kind, covered, expected in [
            ("基础概念和规则介绍", ["2.3"], 1),
            ("系统操作", ["3.1"], 0),
            ("系统操作", ["2.3"], 0),
            ("系统操作", ["2.3", "3.1"], 1),
            ("系统操作", ["2.3", "3.3"], 0),
        ]:
            data = {"query_type": kind, "coverage": [{"id": k, "label": "覆盖"} for k in covered]}
            result = ev._build_answer_completeness(data, "mock-model", 0, [])
            self.assertEqual(result["score"], expected)
        for raw, expected in [(2, 0), (3, 1), (4, 1)]:
            self.assertEqual(ev._build_structure_ux({"score":raw}, "mock-model", 0, [])["score"], expected)

    def test_batch_report_without_uploads(self):
        sample = {"Q":"入口在哪？", "A":"申请人可从申请菜单进入。",
                  "kb":{"hits":[{"file_id":"d1","answer":"申请人可从申请菜单进入。"}]}}
        core = {
            "intent_match":{"label":"完全回答"},
            "answer_completeness":{"query_type":"系统操作","coverage":[
                {"id":"2.3","label":"覆盖"},{"id":"3.1","label":"覆盖"}]},
            "structure_ux":{"score":3}, "context_consistency":{"label":"一致"},
        }
        calc = ev.EvaluatorCalculator()
        calc.embed.is_configured = Mock(return_value=False)
        calc.llm.complete = Mock(side_effect=[
            reply(core), reply({"claims":[{"id":"c1","text":sample["A"]}]}),
            reply({"claims":[{"claim_id":"c1","label":"支持","evidence_doc_id":"d1"}]}),
            reply({"docs":[{"doc_id":"d1","label":"相关"}]}),
        ])
        record = calc.evaluate(sample)
        self.assertEqual(record["overall"], 1)
        self.assertEqual(calc.llm.complete.call_count, 4)
        items = [{"resultId":1, "evaluatorResult":{"kb":{"result":record}}}]
        with patch.object(ind, "OSS_UPLOAD_URL", ""), patch.object(ind, "OSS_BUCKET", ""):
            result = ind.IndicatorCalculator().calculate(items)
        self.assertEqual(result["eval_result"]["eval_report_url"], "")
        report = result["report"]
        self.assertEqual(report["kpi_cards"][0]["value"], 100)
        html = ind._render_report_html(report, report["snapshot"]["rows"])
        self.assertIn(ev.PROMPT_VERSION, html)

    def test_missing_configuration(self):
        client = ev.ModelGatewayClient([])
        client.base_url = client.api_key = ""
        with self.assertRaisesRegex(RuntimeError, "KB_LLM_BASE_URL"):
            client.complete("offline")


if __name__ == "__main__":
    unittest.main()
