# Songshan H3 finals Core integration

The complete prebuilt inference entry and its packaged userspace dependencies are at
https://github.com/Alien4546/songshan-h3-final , runtime commit
`101a7f4261076df09daf5d21de193aa056f52bd9`.

This directory records the final Core-facing attention integration as source.
`nt_mha_backend.cpp` is the eager HYGON BF16 D72/D128 registry extension.
The D128 entry retains its historical `bm32` ABI name; that name does **not**
select the query tile. `selected_d128/bm128_host_symbol_adapter.cpp` forwards
that ABI to the final M128/N16/W4/S1 kernel. The generated C++ launcher includes
the actual selected GPU code object and uses per-device context/module handling.
The selected device library hash and source hashes are in `selected_backend.json`.

The FP32/BF16 CAST implementation remains in `src/infinicore/ops/cast/cast.cc`.
It and the offline OpenMP build settings already match the working runtime and
are unchanged by this source synchronization. Video-VAE D64 M128/N32 is selected
by the InfiniLM runner, rather than by this Core registry extension.

`build_selected_host.py` optionally rebuilds the selected host launcher, symbol
adapter and registry using a matching installed Core and DTK. It writes only to
a new output directory. This source synchronization does not claim that a new
host rebuild was tested or that arbitrary DTK/PyTorch versions are compatible.
For the submitted complete implementation use the pinned public runtime entry;
no manual assembly of source checkouts is required for that entry.

```bash
python3 examples/songshan_h3/build_selected_host.py \
  --core-install /path/to/compatible/InfiniCore/install \
  --output /path/to/new/output
```

The official input script and generation settings are owned by the runner and
remain width768, height928,50 steps,124 frames,seed42 and24FPS.
