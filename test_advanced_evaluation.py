"""Streamlit reruns do not initiate evaluation API traffic."""

from pathlib import Path
from hashlib import sha256
import json
import tempfile
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest

from stage13_store import save_answer


class StudioTests(unittest.TestCase):
    def test_initial_and_rerun_are_offline(self):
        with tempfile.TemporaryDirectory() as folder, patch.dict(
                "os.environ", AI_LAB_DB_PATH=str(Path(folder) / "studio.db")):
            snapshot = dict(question="Where?", evidence=[dict(id="S1", text="Here.")])
            digest = sha256(json.dumps(snapshot, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
            save_answer("q", "Where?", "Here.", snapshot, digest,
                        partition="calibration")
            page = Path(__file__).parent / "lab_pages" / "advanced_evaluation.py"
            with patch("llm_judge.generate_response") as judge_api, \
                 patch("inference.generate_response") as generation_api:
                # Cold imports can exceed Streamlit's 3-second default on Windows.
                app = AppTest.from_file(str(page), default_timeout=30).run()
                self.assertFalse(app.exception)
                self.assertTrue(next(box for box in app.checkbox
                                     if box.label == "Show automated disagreements after independent review").disabled)
                app.run()
                self.assertFalse(app.exception)
                judge_api.assert_not_called()
                generation_api.assert_not_called()


if __name__ == "__main__":
    unittest.main()
