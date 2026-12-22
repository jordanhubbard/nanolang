"""I retain a finite bootstrap shadow deadline on every CI build mode."""
from pathlib import Path
import unittest
import yaml


ROOT = Path(__file__).resolve().parents[1]


class CiShadowTimeout(unittest.TestCase):
    def test_workflow_sets_global_finite_shadow_deadline(self):
        workflow = yaml.safe_load((ROOT / ".github/workflows/ci.yml").read_text())
        deadline = str(workflow["env"]["NANO_SHADOW_TIMEOUT_SECONDS"])
        self.assertRegex(deadline, r"^[0-9]+$")
        self.assertGreaterEqual(int(deadline), 1)
        self.assertLessEqual(int(deadline), 300)

        jobs = workflow["jobs"]
        stage2_job = "sanitizers-stage2" if "sanitizers-stage2" in jobs else "sanitizers"
        for job_name, target in (
            ("build-and-test", "stage1"),
            ("sanitizers-stage1", "sanitize"),
            (stage2_job, "bootstrap3"),
        ):
            with self.subTest(job=job_name):
                commands = "\n".join(step.get("run", "") for step in jobs[job_name]["steps"])
                self.assertRegex(commands, rf"(?m)^\s*make {target}(?:\s|$)")


if __name__ == "__main__":
    unittest.main()
