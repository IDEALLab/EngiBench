# PowerElectronics v1 runtime publication

We used the Linux x86_64 SIF tagged `v1.0.0` to generate the PowerElectronics
dataset. To repeat that run, download the same SIF. For new simulations,
use the [corrected solver on Euler](#corrected-solver-on-euler).

## Download the original SIF

The SIF is stored in GitHub Container Registry:

```text
ghcr.io/ideallab/engibench-power-electronics-v1:v1.0.0
```

For an immutable pull, use its OCI manifest digest:

```bash
apptainer pull power-electronics-v1.sif \
  oras://ghcr.io/ideallab/engibench-power-electronics-v1@sha256:3377ea0e2315e9e83a1f042df1a9f9852bf7098a404ed0adc85c8b01c9a3ca85
```

Verify the downloaded SIF itself before use:

```bash
echo "40816f203b7e1c68ae37f4d9353bd302486d77988b98733c021f1ff71f48ae02  power-electronics-v1.sif" \
  | sha256sum --check
```

The OCI manifest digest identifies the registry manifest; the SIF SHA-256
identifies the exact file used to generate the dataset. The `v1.0.0` tag is a
convenience reference, while the digest-pinned form is the reproducible input.
Apptainer can also pull a standard OCI image using `docker://`, which
converts it to SIF. The `oras://` pull retrieves the archived SIF itself,
preserving its exact file checksum. See the
[Apptainer registry documentation](https://apptainer.org/docs/user/latest/registry.html).

## Download the source packages

GitHub lists `v1.0.0-sources` as the latest version. It contains the Debian
source packages, the sources for `certifi` and `tqdm`, and the GCC source
package for the copy of `libquadmath` distributed with NumPy. Use ORAS to
download these files into an empty directory.

```bash
oras pull ghcr.io/ideallab/engibench-power-electronics-v1:v1.0.0-sources
```

Extract the archive and check the Debian source files:

```bash
tar -xf debian-sources.tar &&
sha256sum --check --quiet SHA256SUMS
```

The SIF has two OCI referrers: an SPDX SBOM and a provenance
bundle containing the definition file, checksums, package manifests, installed
license metadata, and the exact ngspice 44.2 source archive. See
[`power_electronics_v1.NOTICES.md`](power_electronics_v1.NOTICES.md) for the
mixed-license disclosure.

The corresponding dataset is
[`IDEALLab/power_electronics_v1`](https://huggingface.co/datasets/IDEALLab/power_electronics_v1)
at tag `v1.0.0` and commit
`eefad7d727ea1e5bef5e1b7088dea20a9b0cd67f`.

## Corrected solver on Euler

In [#282](https://github.com/IDEALLab/EngiBench/issues/282), the original
ngspice 44.2 build sometimes commanded both complementary switches off when
a repeating control signal crossed its period boundary. Use the corrected
image for new PowerElectronics simulations. The digests above record which
image generated the existing release.

On an Euler x86-64-v3 compute node with Apptainer, run the following from a
directory containing your generated PowerElectronics netlist (`INPUT.net`).

```bash
solver_dir=/cluster/work/fuge/engibench-power-electronics/ngspice-44.2-pe-7357d9c2
image="$solver_dir/candidate.sif"
input=$(realpath -e INPUT.net) &&
output_dir=$(mktemp -d "/cluster/scratch/$USER/pe-v1.XXXXXXXX") &&
printf '%s  %s\n' '7357d9c2f7733a772d7f0d39b3b955647bb8685ad2dffde3c7105de77a7b827b' "$image" | sha256sum --check &&
apptainer run --cleanenv --containall --no-home --no-mount cwd \
  --bind "$input:/input.net:ro" --bind "$output_dir:/measure" --pwd /tmp \
  "$image" /input.net /measure/result.json &&
printf 'Result: %s/result.json\n' "$output_dir"
```

The command verifies the SIF checksum before calling its runscript, mounts
the input read-only and creates a fresh directory in your Euler scratch for
the result.
The output contains the completion status, signed mean voltage, peak-to-peak
voltage, gain error and relative ripple when available. To replay the
independently checked validation circuit, run `"$solver_dir/check-ngspice"`.

| Component | SHA-256 |
| --- | --- |
| Corrected SIF | `7357d9c2f7733a772d7f0d39b3b955647bb8685ad2dffde3c7105de77a7b827b` |
| Corrected library at `/opt/pe-fixed/libngspice.so` | `017d1b78843f1c515dd98f65b6c97930f53a2665b5c49518a55fd909bf68427a` |
| ngspice 44.2 source archive | `e7dadfb7bd5474fd22409c1e5a67acdec19f77e597df68e17c5549bc1390d7fd` |

The shared library uses GCC 12.2, `-O2 -march=x86-64-v3 -ffp-contract=off`,
the [repeating PWL fix](../scripts/ngspice-44.2-pwl-fmod.patch) and an
[experimental change to the transient time step](./ngspice-44.2-representable-step-experimental.patch)
that integrates over the interval represented by successive timestamps.
The runscript uses that library through the ngspice shared API. It uses
SPARSE, one thread, and breakpoints around each switch transition registered
through `ngSpice_SetBkpt`. It sets a maximum step of 31 ps and measures the
output over 1.00–1.06 ms. The bare `ngspice` CLI inside the image still comes
from the original base image.

### Euler validation

- All 300 pilot designs (100 per split) completed. Both objectives agreed
  with the two reference builds within `1e-8 + 5e-5 * abs(reference)`.
- `train[4886]` and `val[2359]` also agreed with an independent numerical
  solution of the circuit equations at that tolerance on two Euler nodes.
- A separate run covered all 13,824 designs. Of the 39 designs with an
  absolute mean voltage at or below 0.25 V, seven exceeded the tolerance
  when rerun at 17 ps (five train, one validation, one test). The private
  results retain their measurements with `convergence_unconfirmed` and
  `objectives_valid=false`. The published `v1.0.0` results and their
  provenance refer to the original run.
