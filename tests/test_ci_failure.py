import unittest

from scripts.ci_failure import classify, rerun_refusal


def job(step="Run test suite", conclusion="failure"):
    return {"conclusion": conclusion, "run_attempt": 1,
            "steps": [{"name": step, "conclusion": conclusion}] if step else []}


class HostedFailureTests(unittest.TestCase):
    def test_runner_diagnostics_are_distinct_from_an_unexplained_signal(self):
        signal = "##[error]Process completed with exit code 143."
        runner = "##[error]The runner has received a shutdown signal."
        self.assertEqual(classify(job(), [], signal).category, "unknown")
        self.assertTrue(classify(job(), [], signal + "\n" + runner).retryable)
        self.assertFalse(classify(job(), [], runner + "\nFAILED (failures=1)").retryable)

    def test_only_final_apt_timeout_counts(self):
        log = "apt attempt 1 failed (exit 137)\napt attempt 2 failed (exit 100)"
        self.assertFalse(classify(job("Install Linux dependencies"), [], log).retryable)
        self.assertTrue(classify(job("Install Linux dependencies"), [], log.rsplit("\n", 1)[0]).retryable)
        self.assertFalse(classify(job(), [], log).retryable)

    def test_pinned_snapshot_failure_is_scoped_to_setup(self):
        log = "#7 E: Failed to fetch https://snapshot.ubuntu.com/ubuntu/abc/Packages 503 Service Unavailable"
        self.assertTrue(classify(job("Build and inspect the pinned image"), [], log).retryable)
        self.assertEqual(classify(job(), [], log).category, "test")

    def test_missing_log_does_not_infer_runner_loss(self):
        cancelled = job(None, "cancelled")
        self.assertEqual(classify(cancelled, [], "").category, "unknown")
        annotated = [{"annotation_level": "failure", "message": "The hosted runner lost communication."}]
        self.assertTrue(classify(cancelled, annotated, "").retryable)
        annotated[0]["message"] = "The configuration 'macos-14-arm64-us-default' is not supported"
        config = classify(cancelled, annotated, "")
        self.assertEqual(config.category, "infrastructure")
        self.assertFalse(config.retryable)

    def test_bound_and_workflow_completion(self):
        failed = job()
        run = {"status": "completed", "run_attempt": 1}
        result = classify(failed, [], "##[error]The runner has received a shutdown signal.")
        self.assertIsNone(rerun_refusal(failed, run, result))
        self.assertIsNotNone(rerun_refusal(failed, dict(run, status="in_progress"), result))
        self.assertIsNotNone(rerun_refusal(failed, dict(run, run_attempt=2), result))
        self.assertIsNotNone(rerun_refusal(dict(failed, run_attempt=2), run, result))
        self.assertIsNotNone(rerun_refusal(failed, run, classify(failed, [], "FAILED (errors=1)")))
