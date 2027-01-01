# Unknown and invalid resource measurements

The compatibility resource manager reports `nivel_recursos="desconocido"`
when CPU, RAM, and GPU utilization provide no valid percentage measurement.
Missing, non-finite, boolean, out-of-range, and non-numeric values are not
treated as evidence that the system is idle.

CPU and RAM utilization must be finite percentages in the range 0–100.
Available system RAM and free GPU VRAM must be finite, non-negative values
that do not exceed their corresponding measured total capacity.
A stale hardware-profile RAM snapshot is never used as a substitute for current
available-RAM telemetry during capacity planning.
ML and DL capacity require valid CPU and RAM utilization below 90% and
positive current available system RAM. DL additionally requires CUDA and at
least 2 GiB of measured free VRAM.
Invalid measurements are excluded from capacity decisions.

When at least one valid utilization measurement exists, the resource level
is derived from the available measurements. Downstream training decisions
must reject an unknown resource level rather than interpreting it as
`disponible`.

This is an advisory resource assessment. It does not reserve hardware or
guarantee that a later training workload will fit.
