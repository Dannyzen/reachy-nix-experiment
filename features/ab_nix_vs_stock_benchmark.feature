Feature: Scientific 15-Test A/B Benchmark of Nix Closure vs Stock Debian OS on Simulator
  As a robotics systems engineer deciding whether to ship NixOS on Reachy Mini
  I want a counterbalanced paired 15-test A/B benchmark measuring runtime latency and accuracy
  So that shipping decisions rely on Holm-Bonferroni corrected statistical evidence and 95% bootstrap CIs

  Scenario: Counterbalanced ABBA trial schedule eliminates temporal drift
    Given a paired A/B test with 6 trials
    When the ABBA execution schedule is generated
    Then even trials run Stock Debian first and Nix second
    And odd trials run Nix first and Stock Debian second

  Scenario: Paired statistical engine computes bootstrap 95% CI, Wilcoxon p-value, and Holm-Bonferroni FWER
    Given 15 paired benchmark tests T01 through T15 with runtime and accuracy observations
    When the 15-test suite is evaluated at alpha 0.05 with 5000 bootstrap resamples
    Then every test reports mean, median, p95, bootstrap 95% CI, paired t and Wilcoxon p-values, and Cohen's dz
    And Holm-Bonferroni adjusted p-values control family-wise error across all 15 tests
    And subsystem slice summaries aggregate runtime and accuracy parity across architectural layers

  Scenario: Fail-closed validation rejects NaN, missing, or mismatched paired observations
    Given paired runtime samples containing NaN or mismatched trial counts
    When statistical evaluation is requested
    Then an ABBenchmarkError is raised with zero silent imputation
