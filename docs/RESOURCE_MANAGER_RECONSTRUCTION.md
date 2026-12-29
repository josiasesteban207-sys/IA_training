# Resource manager compatibility

The old ResourceManager now reports unknown CPU/RAM/GPU utilization as None
instead of silently substituting zero. CUDA free VRAM is read from the runtime
when available. GPU utilization remains unknown because PyTorch memory APIs do
not provide a reliable total device utilization percentage.

The manager is read-only and advisory. It does not select a device, modify
training settings, or launch jobs. Hybrid capability remains false while the
hybrid training engine is intentionally blocked.
