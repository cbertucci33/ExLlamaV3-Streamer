# Source provenance

- Upstream: https://github.com/turboderp-org/exllamav3
- Baseline: v1.7.2. The upstream tree is imported in this repository at commit
  `be72e87` ("Publish upstream-based disk-backed calibration source"); that
  upstream revision's own sha is not recorded in this checkout, so re-deriving the
  merge base needs the v1.7.2 source archive.
- License: MIT; original copyright preserved in LICENSE.
- Release strategy: clean source snapshot plus reviewed conversion changes.
- Original upstream README: UPSTREAM_README.md.

No private Git history is included. Upstream CI and funding configuration are
omitted because their release jobs and sponsorship settings belong to upstream.
The Python package and imports remain named `exllamav3` for compatibility.
The package version is the upstream base version, not a separate wheel release.
Do not install upstream wheels expecting this checkout's conversion changes.

The nine added conversion modules implement row packs, disk input slices,
checkpoint recovery, Hessian ownership, affinity samples, external diagonal
loading, quantization configuration, and chunked output:
conversion/affinity_store.py, conversion/disk_calibration.py,
conversion/disk_runtime.py, conversion/external_diagonals.py,
conversion/hessian_store.py, conversion/moe_affinity.py,
conversion/quant_config.py, conversion/state_store.py, conversion/streaming.py. Integration changes are in conversion/compile.py,
conversion/convert_model.py, conversion/moe_affinity.py, loader/safetensors_alt.py,
modules/block_sparse_mlp.py, modules/dsv4.py, modules/hyperconnections.py,
modules/module.py, and sc_measure.py. The latter only defers the optional
datasets import; sensitivity module streaming is inherited from upstream.
