# Controls

This is a control template, not an operating control. Each row names a NIST control this repo supports and the command that shows it. "Supports" means the repo is evidence toward the control. It does not mean that any system has put the control in place or that the control works there.

<!-- controls:begin sha=fd672f8c -->
| framework | control | control title | what this repo does | proving command |
|---|---|---|---|---|
| NIST AI RMF 1.0 | MEASURE 2.3 | AI systems evaluated for trustworthy characteristics | Turns the recall gate RED when the recall floor cannot be met. | `python3 -m pytest -q tests/test_gate.py::test_gate_red_when_floor_unreachable` |
| NIST AI RMF 1.0 | MEASURE 3.1 | Mechanisms for tracking AI risks over time | Returns GREEN on a clean embedding sample and RED on a shifted one. | `python3 -m pytest -q tests/test_drift.py::test_cli_green_on_clean_red_on_shifted` |
| NIST SP 800-53 Rev 5 | SA-11 | Developer Testing and Evaluation | Runs the gate, metric, embedding and drift tests. | `make test` |
<!-- controls:end -->

The OSCAL file [controls/assessment-results.json](controls/assessment-results.json) also holds the 3 SP 800-53 and AI RMF rows. The receipts-to-oscal tool wrote it in OSCAL 1.1.x from one run of each command. It leaves out the CSF 2.0, SSDF and AI 600-1 rows, because the tool reads only SP 800-53 and AI RMF ids. A script writes this page. To change it, edit the row source and rebuild.
