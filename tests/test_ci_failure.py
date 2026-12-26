import io
import subprocess
import unittest
from contextlib import redirect_stderr
from unittest.mock import call, patch

from scripts.ci_failure import classify, fetch_job_log, rerun_refusal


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

    def test_docker_deadline_classifies_an_active_snapshot_fetch(self):
        timeout = "Command '['docker', 'build', '.github/containers/instrumented']' timed out after 1500 seconds"
        image = job("Build and inspect the pinned image")
        for progress in ("Ign", "Get"):
            with self.subTest(progress=progress):
                fetch = f"#11 1479.2 {progress}:312 https://snapshot.ubuntu.com/ubuntu/20261019T000000Z noble/main"
                self.assertTrue(classify(image, [], fetch + "\n" + timeout).retryable)
                self.assertFalse(classify(image, [], fetch + "\n#11 DONE 1480.0s\n" + timeout).retryable)
                self.assertFalse(classify(job(), [], fetch + "\n" + timeout).retryable)
                other_archive = fetch.replace("snapshot.ubuntu.com", "archive.ubuntu.com")
                self.assertFalse(classify(image, [], other_archive + "\n" + timeout).retryable)
        self.assertFalse(classify(image, [], timeout).retryable)

    def test_capture_tool_identity_failure_requires_requalification(self):
        log = "ValueError: I require the qualified capture clang identity; requalify changed tools."
        result = classify(job("Select qualified Darwin capture tools"), [], log)
        self.assertEqual(result.category, "infrastructure")
        self.assertFalse(result.retryable)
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


class JobLogRetrievalTests(unittest.TestCase):
    repo = "owner/project"
    route = "actions/jobs/123/logs"
    command = ["gh", "api", f"repos/{repo}/{route}"]
    raw_command = [*command, "--allow-escape-sequences"]
    run_options = dict(capture_output=True, text=True, check=True, timeout=90)

    @patch("scripts.ci_failure.subprocess.run")
    def test_reads_ansi_log_from_current_gh(self, run):
        log = "\x1b[31mFAILED (failures=1)\x1b[0m\n"
        run.return_value = subprocess.CompletedProcess(self.raw_command, 0, stdout=log)
        result = classify(job(), [], fetch_job_log(self.repo, self.route))
        self.assertEqual(result.category, "test")
        self.assertFalse(result.retryable)
        run.assert_called_once_with(self.raw_command, **self.run_options)

    @patch("scripts.ci_failure.subprocess.run")
    def test_falls_back_when_old_gh_does_not_recognize_the_option(self, run):
        run.side_effect = [
            subprocess.CalledProcessError(1, self.raw_command,
                                          stderr="unknown flag: --allow-escape-sequences\n\nUsage:"),
            subprocess.CompletedProcess(self.command, 0, stdout="apt attempt 1 failed (exit 124)\n"),
        ]
        log = fetch_job_log(self.repo, self.route)
        self.assertTrue(classify(job("Install Linux dependencies"), [], log).retryable)
        self.assertEqual(run.call_args_list, [
            call(self.raw_command, **self.run_options),
            call(self.command, **self.run_options),
        ])

    @patch("scripts.ci_failure.subprocess.run")
    def test_unavailable_logs_leave_runner_annotations_available(self, run):
        for message in ("gh: HTTP 404", "gh: Gone (HTTP 410)", "BlobNotFound"):
            with self.subTest(message=message), redirect_stderr(io.StringIO()) as stderr:
                run.side_effect = subprocess.CalledProcessError(1, self.raw_command, stderr=message)
                log = fetch_job_log(self.repo, self.route)
                self.assertEqual(log, "")
                self.assertIn("expired or unavailable", stderr.getvalue())
                annotations = [{"annotation_level": "failure", "message": "The runner has lost communication."}]
                self.assertTrue(classify(job(None, "cancelled"), annotations, log).retryable)

    @patch("scripts.ci_failure.subprocess.run")
    def test_other_errors_propagate_without_fallback(self, run):
        error = subprocess.CalledProcessError(1, self.raw_command, stderr="gh: Forbidden (HTTP 403)")
        run.side_effect = error
        with self.assertRaises(subprocess.CalledProcessError) as caught:
            fetch_job_log(self.repo, self.route)
        self.assertIs(caught.exception, error)
        run.assert_called_once_with(self.raw_command, **self.run_options)
