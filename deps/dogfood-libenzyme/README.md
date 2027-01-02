# Public dogfood libEnzyme artifacts

`install.jl` provisions the native repair build declared by this Enzyme.jl
checkout. It supports official Julia 1.10 (LLVM 15.0.7) and Julia 1.13
(LLVM 20.1.8), Linux x86_64 with glibc; the acceptance target is Ubuntu 24.04. Other Julia versions,
architectures and operating systems currently have no public artifact here.
Fleet builds and the separate aarch64 build recipe retain their own setup.

## Consumer setup

Run these commands from the consumer's project directory. Keep the Enzyme
checkout at the same path for the lifetime of the environment. CI may check
out a reviewed source commit instead of the moving `dogfood` branch.

```sh
git clone --branch dogfood https://github.com/nsiccha/Enzyme.jl.git Enzyme.jl
JULIA_PKG_PRECOMPILE_AUTO=0 julia --startup-file=no --project=. -e '
    using Pkg
    Pkg.develop([
        PackageSpec(path="Enzyme.jl/lib/EnzymeCore"),
        PackageSpec(path="Enzyme.jl"),
    ])
    Pkg.instantiate(; allow_autoprecomp=false)
'
julia --startup-file=no Enzyme.jl/deps/dogfood-libenzyme/install.jl .
julia --startup-file=no --project=. Enzyme.jl/deps/dogfood-libenzyme/canaries.jl
# Run the consumer tests in this environment after setup succeeds.
```

A clone per environment compiles Enzyme, and every package that loads it, once per
environment, because Julia reuses a compiled package only at the same source path.
Environments that add both packages by URL and commit share one read-only folder per
package in the Julia depot, and with it the compiled packages:

```sh
JULIA_PKG_PRECOMPILE_AUTO=0 julia --startup-file=no --project=. -e '
    using Pkg
    url, rev = "https://github.com/nsiccha/Enzyme.jl", "<full dogfood commit>"
    Pkg.add([
        PackageSpec(; url, rev, subdir="lib/EnzymeCore"),
        PackageSpec(; url, rev),
    ])
'
enzyme=$(julia --startup-file=no --project=. -e 'print(dirname(dirname(Base.find_package("Enzyme"))))')
julia --startup-file=no "$enzyme/deps/dogfood-libenzyme/install.jl" .
julia --startup-file=no --project=. "$enzyme/deps/dogfood-libenzyme/canaries.jl"
```

Name EnzymeCore too, at the same commit: Julia 1.10 otherwise installs a registered one.

The installer loads Preferences from a temporary copy of its own small Julia project
and writes nothing beside itself. It checks that the target environment resolves
Enzyme to this source directory, and EnzymeCore to its `lib/EnzymeCore` or to a
separate copy with the same files. It then downloads the artifact through Julia's
artifact store, verifies its tree hash and both library SHA256 hashes, and writes the
two `Enzyme_jll` paths to the target's local preferences. Preferences may add
`Enzyme_jll` to the project's `[extras]` table so those settings take effect.
Other preferences are preserved. Start a new Julia process afterward. Until the declared
build loads, `using Enzyme` prints a warning that names both libraries.

The installer also writes `.dogfood-libenzyme/Artifacts.toml` in the target environment,
in a directory that git ignores. It tells Pkg that the environment uses the library:
Pkg does not read preferences, and its cleanup (`Pkg.gc`, which `Pkg.rm`, `Pkg.up`,
`Pkg.pin` and `Pkg.free` also start about once a week) deletes artifacts that no recorded
file names. Installing another build or deleting the environment releases the library.
Run the installer again in an environment without this directory, such as one that an
older installer set up or a copy at a new path.

The canaries verify the loaded source paths, both loaded library hashes,
`Enzyme.dogfood_libenzyme().matches`, a quadratic derivative, and a running-max
derivative that exercises native repairs. A path containing a native commit
alone is insufficient provenance: the hash checks matter too.

No KB service, fleet filesystem, native compiler or private credential is
needed. Julia package downloads and the GitHub release asset must be reachable
on the first install. Julia's usual depot cache reuses the downloaded artifact;
the installer verifies cached bytes on every run. Do not copy local preference
files between machines: rerun the installer to write paths for that depot.

The archive URL, SHA256 and artifact tree hash are pinned in `Artifacts.toml`.
`bundle.toml` (LLVM 15) and `bundle-llvm20.toml` pin the native source and each
library's SHA256. The running Julia minor version selects its bundle; the
exact LLVM version must match too. A changed native
declaration without a matching bundle fails before preferences change. The
installer never substitutes the stock JLL or an older repair build. Support for
a new declaration requires a new verified artifact and updated metadata in the
same source change.

## Preparing the next artifact

The release archive contains `<native-commit>/llvm<major>/`, with both shared
libraries, `SHA256SUMS`, `BUILD_INFO.toml` and the license from that native
source commit. `package.jl` packages existing libraries; it does not compile
them. It refuses a library or bundle file that names a folder under `/home` or
`/Users`; `build.sh` leaves those out. First update the matching bundle file from
verified build records, then run:

```sh
julia --startup-file=no deps/dogfood-libenzyme/package.jl \
    /path/to/verified/llvm15 /path/to/native/repository.git /path/to/new/output
# For Julia 1.13, select the LLVM 20 metadata explicitly:
julia --startup-file=no deps/dogfood-libenzyme/package.jl \
    /path/to/verified/llvm20 /path/to/native/repository.git /path/to/new/output \
    deps/dogfood-libenzyme/bundle-llvm20.toml
```

Review the generated `Artifacts.toml` and add its binding to this directory's
file, retaining bindings for other supported runtimes. Validate
the archive with official Julia in a clean Ubuntu 24.04 environment that has
neither the build store nor a fleet depot mounted. Test the installer, cache
reuse, integrity failures (`test_artifact.jl`) and `canaries.jl`. Before
publication, a local HTTP server can serve the exact archive while a disposable
source copy substitutes only the download URL. After publication, repeat the
download through the public URL in a fresh depot.

Publish under the native repository's `dogfood-<full-native-commit>` release
tag, targeting that exact source commit. The asset name includes the full
native commit, LLVM version and platform. Never replace an existing asset with
different bytes; use a new reviewed artifact and binding. Publish the release
and source metadata together so consumers can obtain the declared build.

## Linux x86_64 build host

The build host runs `build.sh`, `lit.sh` and `relink.py` from its shared build
directory. A user systemd path unit starts a one-shot refresh when the local
Enzyme.jl mirror receives a new `refs/kb-fetched/local/dogfood` tip. It also
requests a refresh at startup to catch up on changes made while it was off.
This requires a Git mirror with file-based refs and an active user manager.

On the build host, run the following from this directory in a reviewed
checkout to install the updater and its units. Repeat this setup if the
updater or units themselves change.

```sh
dest="$HOME/.local/state/kb-agents/libenzyme-dogfood"
units="$HOME/.config/systemd/user"
mkdir -p "$dest" "$units"
install -m 700 sync-build-tools.sh "$dest/"
install -m 600 libenzyme-build-tools.path libenzyme-build-tools.service "$units/"
systemctl --user daemon-reload
systemctl --user enable libenzyme-build-tools.path
systemctl --user restart libenzyme-build-tools.path
```

The updater stages all three executable files from one commit before
replacing each changed file by rename. Running builds retain their open
scripts. It leaves the native sources, build trees and libraries alone.
Check the last refresh with `journalctl --user -u libenzyme-build-tools.service`.
After correcting a failed publication, retry immediately with
`systemctl --user start libenzyme-build-tools.service`.
