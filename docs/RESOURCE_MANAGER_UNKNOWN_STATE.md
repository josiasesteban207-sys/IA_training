# Unknown resource measurements

The compatibility resource manager reports `nivel_recursos="desconocido"`
when CPU, RAM, and GPU utilization provide no valid percentage measurement.
Missing, non-finite, boolean, out-of-range, and non-numeric values are not
treated as evidence that the system is idle.

When at least one valid measurement exists, the level is derived from the
available measurements. ML and DL capability flags remain independently
dependent on their required capacity checks. Downstream training decisions
must reject an unknown resource level rather than interpreting it as
`disponible`.

This is an advisory resource assessment. It does not reserve hardware or
guarantee that a later training workload will fit.
