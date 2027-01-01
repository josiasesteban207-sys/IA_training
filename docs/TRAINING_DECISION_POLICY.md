# Conservative training decisions

TrainingDecisionEngine is an advisory planner. It now fails closed when
resource state is critical or unknown, or when no training mode has confirmed
capacity. Deep learning requires agreement between the hardware CUDA probe and
the resource manager's measured GPU/VRAM capability. Large datasets fall back
to ML when GPU capacity is not confirmed and ML capacity is available.

The confidence field is a heuristic selection score. It is not a calibrated
probability, a guarantee of training success, or a predicted accuracy score.

Hybrid training remains disabled until its execution, evaluation and recovery
contracts are validated. The planner does not start a training job.
