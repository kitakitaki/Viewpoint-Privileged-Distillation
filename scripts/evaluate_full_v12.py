"""Original-resolution and fixed predicted-mask comparisons for frozen v12."""

import evaluate_fusion_full_v8 as evaluation
from fusion_student_v12 import ROOT, MetricInputAdapter

if __name__ == "__main__":
    evaluation.ROOT = ROOT
    evaluation.MetricInputAdapter = MetricInputAdapter
    evaluation.main()
