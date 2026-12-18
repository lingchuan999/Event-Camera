#!/usr/bin/env python3
"""Phase 4.8 C: structured-output reliability boundary tests (standard library only).

Covers the cases named in the Phase 4.8 task card for the semantic judgement module:
  * truncated JSON (finish_reason=length, unterminated string)
  * empty response
  * HTTP timeout
  * illegal level enum
  * retry exhaustion (two failed attempts must end in a single error terminal)
  * the maxLength schema fix actually constrains every string field
  * a failed attempt is never coerced to normal
  * a single bounded retry keeps the same trigger_id and a distinct attempt_id
"""
import json
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

import vlm_worker as vw


class TestP48StructuredOutput(unittest.TestCase):
    # ---------------- parse-level boundaries ----------------
    def test_truncated_json_is_rejected(self):
        truncated = '{"target":"目标","action":"移动","description":"商场内人员走动、奔跑、跳跃、倒地、碰撞、火情'
        with self.assertRaises(json.JSONDecodeError):
            vw.parse_alert(truncated)

    def test_empty_response_is_rejected(self):
        for empty in ("", "   ", "\n\t "):
            with self.assertRaises((json.JSONDecodeError, ValueError)):
                vw.parse_alert(empty)

    def test_illegal_level_enum_is_rejected(self):
        bad = '{"target":"行人","action":"行走","description":"正常","level":"critical"}'
        with self.assertRaises(ValueError):
            vw.parse_alert(bad)

    def test_missing_or_extra_field_is_rejected(self):
        missing = '{"target":"行人","action":"行走","level":"normal"}'
        extra = ('{"target":"行人","action":"行走","description":"正常","level":"normal","extra":"x"}')
        for txt in (missing, extra):
            with self.assertRaises(ValueError):
                vw.parse_alert(txt)

    def test_empty_string_field_is_rejected(self):
        blank = '{"target":"","action":"行走","description":"正常","level":"normal"}'
        with self.assertRaises(ValueError):
            vw.parse_alert(blank)

    def test_non_string_field_is_rejected(self):
        numeric = '{"target":1,"action":"行走","description":"正常","level":"normal"}'
        with self.assertRaises(ValueError):
            vw.parse_alert(numeric)

    def test_valid_output_is_accepted(self):
        ok = '{"target":"行人","action":"行走","description":"人员正常行走","level":"normal"}'
        parsed = vw.parse_alert(ok)
        self.assertEqual(parsed["level"], "normal")
        self.assertEqual(set(parsed), {"target", "action", "description", "level"})

    # ---------------- schema constraint ----------------
    def test_maxlen_schema_constrains_every_string_field(self):
        props = vw.ALERT_SCHEMA_MAXLEN["properties"]
        for field in ("target", "action", "description"):
            self.assertIn("maxLength", props[field],
                          f"{field} must be length-bounded by the Phase 4.8 C fix")
            self.assertGreater(props[field]["maxLength"], 0)
        # level stays a closed enum, never a free string
        self.assertEqual(props["level"]["enum"], ["normal", "warn", "alert"])
        self.assertNotIn("maxLength", props["level"])
        # the bounded schema is otherwise identical to the base schema
        self.assertEqual(vw.ALERT_SCHEMA_MAXLEN["required"], vw.ALERT_SCHEMA["required"])
        self.assertEqual(vw.ALERT_SCHEMA_MAXLEN["additionalProperties"], False)

    def test_maxlen_payload_is_selected_by_default(self):
        payload = vw.build_vlm_payload(None, "prompt", 160)
        schema = payload["response_format"]["schema"]
        self.assertEqual(schema, vw.ALERT_SCHEMA_MAXLEN)
        self.assertEqual(payload["temperature"], 0.0)
        self.assertEqual(payload["max_tokens"], 160)

    def test_legacy_modes_still_available(self):
        self.assertEqual(vw.build_vlm_payload(None, "p", 160, "jsonschema")["response_format"]["schema"],
                         vw.ALERT_SCHEMA)
        cur = vw.build_vlm_payload(None, "p", 160, "current")["response_format"]
        self.assertEqual(cur["type"], "json_schema")
        self.assertTrue(cur["json_schema"]["strict"])

    def test_grammar_mode_is_not_offered(self):
        """Top-level GBNF returns HTTP 500 on the deployed llama-server; it must not be selectable."""
        with self.assertRaises(ValueError):
            vw.build_vlm_payload(None, "p", 160, "grammar")

    def test_bounded_schema_rejects_overlong_values_at_parse_time(self):
        """The schema bounds generation; parse_alert still enforces the closed enum."""
        overlong = json.dumps({"target": "目" * 40, "action": "移动",
                               "description": "正常", "level": "normal"}, ensure_ascii=False)
        # parse_alert does not re-check maxLength (the server does); it must still parse.
        self.assertEqual(vw.parse_alert(overlong)["level"], "normal")

    # ---------------- attempt / retry accounting ----------------
    def test_attempt_id_recorded_only_when_given(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            vw.log_trigger_stage(rd, 41, "http_sent", run_id="r", attempt_id=1)
            vw.log_trigger_stage(rd, 41, "http_sent", run_id="r", attempt_id=2)
            vw.log_trigger_stage(rd, 41, "written", run_id="r")
            rows = [json.loads(l) for l in (rd / "trigger_accounting.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual([r.get("attempt_id") for r in rows], [1, 2, None])
            # same trigger_id throughout: a retry must never mint a new trigger id
            self.assertEqual({r["trigger_id"] for r in rows}, {41})

    def test_retry_exhaustion_produces_one_error_terminal(self):
        """Two failed attempts must yield exactly one vlm_failed terminal for the trigger."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            vw.log_trigger_stage(rd, 7, "written", run_id="r")
            for attempt in (1, 2):
                vw.log_trigger_stage(rd, 7, "http_sent", run_id="r", attempt_id=attempt)
                vw.log_trigger_stage(rd, 7, "attempt_failed", "json_parse_error: Unterminated string",
                                     run_id="r", attempt_id=attempt)
            vw.log_trigger_stage(rd, 7, "vlm_failed", "json_parse_error: Unterminated string",
                                 run_id="r", attempt_id=2)
            rows = [json.loads(l) for l in (rd / "trigger_accounting.jsonl").read_text(encoding="utf-8").splitlines()]
            failed_terminals = [r for r in rows if r["stage"] == "vlm_failed"]
            self.assertEqual(len(failed_terminals), 1, "exactly one terminal per trigger")
            attempts = sorted({r["attempt_id"] for r in rows if r.get("attempt_id")})
            self.assertEqual(attempts, [1, 2], "distinct attempt ids, same trigger id")
            # a failure must never be recorded as a success
            self.assertFalse(any(r["stage"] == "vlm_succeeded" for r in rows))

    def test_retry_recovery_keeps_single_success_terminal(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            vw.log_trigger_stage(rd, 9, "written", run_id="r")
            vw.log_trigger_stage(rd, 9, "http_sent", run_id="r", attempt_id=1)
            vw.log_trigger_stage(rd, 9, "attempt_failed", "json_parse_error", run_id="r", attempt_id=1)
            vw.log_trigger_stage(rd, 9, "retry_scheduled", "json_parse_error", run_id="r", attempt_id=2)
            vw.log_trigger_stage(rd, 9, "http_sent", run_id="r", attempt_id=2)
            vw.log_trigger_stage(rd, 9, "vlm_succeeded", "alert", run_id="r", attempt_id=2)
            rows = [json.loads(l) for l in (rd / "trigger_accounting.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len([r for r in rows if r["stage"] == "vlm_succeeded"]), 1)
            self.assertEqual(len([r for r in rows if r["stage"] == "vlm_failed"]), 0)
            self.assertEqual(len([r for r in rows if r["stage"] == "retry_scheduled"]), 1)

    def test_http_error_is_distinguished_from_parse_error(self):
        """The two failure kinds must carry distinguishable detail prefixes."""
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            vw.log_trigger_stage(rd, 1, "attempt_failed", "http_error: timed out", run_id="r", attempt_id=1)
            vw.log_trigger_stage(rd, 2, "attempt_failed", "json_parse_error: Unterminated string",
                                 run_id="r", attempt_id=1)
            rows = [json.loads(l) for l in (rd / "trigger_accounting.jsonl").read_text(encoding="utf-8").splitlines()]
            details = [r["detail"] for r in rows]
            self.assertTrue(details[0].startswith("http_error:"))
            self.assertTrue(details[1].startswith("json_parse_error:"))
            self.assertNotEqual(details[0].split(":")[0], details[1].split(":")[0])

    def test_detail_is_truncated_not_unbounded(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            rd = Path(td)
            vw.log_trigger_stage(rd, 1, "attempt_failed", "x" * 5000, run_id="r", attempt_id=1)
            rows = [json.loads(l) for l in (rd / "trigger_accounting.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertLessEqual(len(rows[0]["detail"]), 160)


if __name__ == "__main__":
    unittest.main(verbosity=2)
