import importlib.util, unittest
from pathlib import Path
from unittest.mock import patch
ROOT=Path(__file__).resolve().parents[1]
spec=importlib.util.spec_from_file_location("pressure_lab",ROOT/"scripts/pressure_lab.py")
module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)

class PressureGateTests(unittest.TestCase):
    def test_stream_missing_done_fails(self):
        with patch.object(module,"post",return_value={"latency_ms":1,"events":1,"done":False}):
            result=module.run_group("http://stub",1,1,True,4)
        self.assertEqual(result["errors"],1)
        self.assertEqual(result["success"],0)

    def report(self,health_flag,follow):
        return {"health":{"cancel_on_disconnect":health_flag},"baseline_4_tokens":{"latency_ms":100},
                "normal":{"errors":0},"stream":{"errors":0,"results":[{"ok":True,"done":True}]},
                "disconnect":{"followup_request":{"latency_ms":follow}}}

    def test_expect_cancel_requires_health_flag(self):
        self.assertEqual(module.evaluate_status(self.report(False,120),True)["status"],"failed")

    def test_expect_cancel_requires_low_followup(self):
        self.assertEqual(module.evaluate_status(self.report(True,300),True)["status"],"failed")

    def test_expect_cancel_passes_with_cooperative_cancel(self):
        self.assertEqual(module.evaluate_status(self.report(True,120),True)["status"],"passed")

if __name__=="__main__":unittest.main()
