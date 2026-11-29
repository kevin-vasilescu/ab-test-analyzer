"""Turn raw A/B test data into a trustworthy verdict."""

from ab_test_analyzer.analysis import ExperimentResult, analyze
from ab_test_analyzer.config import Config, DataError
from ab_test_analyzer.io import load_experiment
from ab_test_analyzer.power import sample_size_binary, sample_size_mean
from ab_test_analyzer.srm import srm_test
from ab_test_analyzer.stats import two_proportion_test, welch_test
from ab_test_analyzer.variance import cuped_adjust

__version__ = "0.1.0"

__all__ = [
    "Config",
    "DataError",
    "ExperimentResult",
    "analyze",
    "cuped_adjust",
    "load_experiment",
    "sample_size_binary",
    "sample_size_mean",
    "srm_test",
    "two_proportion_test",
    "welch_test",
]
