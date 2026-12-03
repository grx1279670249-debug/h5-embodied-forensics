"""Run the targeted public policy regressions within the recorded resource budget."""
import unittest
from io19 import OUT, check, save
from forensics.tests.test_h5_ultrasound_quotas import UltrasoundQuotaTests

suite=unittest.defaultTestLoader.loadTestsFromTestCase(UltrasoundQuotaTests)
result=unittest.TextTestRunner(verbosity=2).run(suite)
save(OUT/"policy_tests.json",dict(status="PASS" if result.wasSuccessful() else "FAIL",tests=result.testsRun,
                                    failures=len(result.failures),errors=len(result.errors)))
check(result.wasSuccessful() and result.testsRun>=3,"quota policy regression")
