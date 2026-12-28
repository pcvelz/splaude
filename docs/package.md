# Package

Release archives contain no Hugging Face credentials.
Users accessing private models supply their own `HF_TOKEN` or Hugging Face login.

Release versions are three-part, `x.y.z`, with no `v` prefix: one minor ahead
of the upstream version the fork is based on, so Splash 1.9.1 is Splaude
1.10.1. A beta adds `-rc.N`. Use the same version in all three commands:

```sh
VERSION=1.10.1  # the release being built
make package RELEASE_VERSION=$VERSION
make package-bottle RELEASE_VERSION=$VERSION
make package-check RELEASE_VERSION=$VERSION
```

`make package` writes the runtime archive,
`dist/splash-<version>-arm64-macos26.tar.gz`, its checksum beside it
(`<archive>.sha256`) and the formula, `dist/splaude.rb`; `make package-bottle`
adds the bottle to `dist/` and its block to the formula. These commands do not
publish. Build bottles on the oldest supported macOS. Bottle/check commands use
a temporary tap and remove their installation; they refuse to replace an
existing Splash installation. The install check requires a poured bottle and
runs the bundled launcher without a compiler or separate Python installation.

To publish, make the archive and the bottle from a clean checkout of the
verified release commit, its notes committed: a release carries only an
archive whose `release.json` says `make package` built it from a clean
checkout of that commit. Tag that commit in `pcvelz/splaude` with the version
(no `v` prefix), preserving existing history and tags. Make the GitHub release
with `gh release create` and upload the runtime archive, its `.sha256` file and
the bottle from `dist/` with `gh release upload`. Then commit
`dist/splaude.rb` as `Formula/splaude.rb` in `pcvelz/homebrew-tap`; only the
formula ships there, and its URLs must point to the published release assets.
After the tap update,
verify a fresh install and an upgrade from the previous release through the
public tap, including a real model request and preservation of user data. Run
`brew trust --formula pcvelz/tap/splaude`, then
`brew audit --strict --online pcvelz/tap/splaude`.

The formula was called `splash-claude` before the rename to `splaude`. The tap
carries `formula_renames.json` (`{"splash-claude": "splaude"}`), so
`brew upgrade` moves existing installs to the new name; the formula also keeps
`splash-claude` as a symlink to `splaude`.

`make -o build/splash package` ships an engine built on another Mac as it is:
without `-o` `make` compiles the engine again where this Mac lacks its SDK. It
stops where the engine was not built from this checkout's sources, but looks at
`build/splash` alone: compare the SHA-256 of `splash.metallib` and
`host-step.metallib` in the archive with those of the Mac that built them.
Kernels of another version, or a missing `host-step.metallib`, go unnoticed.

Before publishing, verify that the models the README names and the draft
repositories of `families.FAMILIES` are publicly accessible. Check the installed
bottle on a supported Mac without developer tools; building from the source tree
is not an installation check.

The runtime package holds the engine, Python and what git tracks under
`install/` and `server/`, so no stray file or token. It ships its modules'
bytecode, compiled at the build, as the runtime writes none and each process
would otherwise compile what it imports (a one-shot `splash --version` starts
in 47 ms instead of 170, the server's imports take 0.53 s instead of 1.14); it
is checked by no time stamp, as the signed runtime's sources never change, and
each build writes the same bytes. Homebrew deletes the bytecode from a bottle,
so there the first run writes it, except the PDF worker's. User model links
survive upgrades; downloads remain in the Hugging Face cache.

`install/requirements.txt` pins each Python package with the SHA-256 of its
wheels, so that a package, as `make install`, takes those files alone. The
hashes of a new version are in what
`pip install --dry-run --ignore-installed --only-binary=:all: --report - NAME==VERSION`
prints with Python 3.12, 3.13 and 3.14.

## Private test releases

Testers can install a build before it is public, from a private Hugging Face
repository:

```sh
make package RELEASE_VERSION=$VERSION
make publish-test RELEASE_VERSION=$VERSION TEST_RELEASE_REPO=owner/splash-releases
```

`make publish-test` (`dev/tools/publish_test.py`) uploads the archive, its
checksum, the tester installer `dev/tools/install.sh` and `latest`, which
names this version, to `TEST_RELEASE_REPO` with the developer's own
`hf auth login`, creating the repository as a private one if it does not
exist; `publish_test.py --no-latest` uploads without moving `latest`. It
prints the command testers run with a read token for the repository in
`SPLASH_TOKEN`: curl reads the token's header from its standard input, so the
token is in no command line or URL. After `--no-latest`, the command names this
version in `SPLASH_VERSION`. The installer requires an Apple Silicon Mac on
macOS 26.4 or newer. It downloads the version `latest` names, or
`SPLASH_VERSION`, checks its SHA-256, unpacks it under
`~/Library/Application Support/Splash/app`, points `current` at it, writes a
`splash` command into `/opt/homebrew/bin` or `/usr/local/bin` when writable,
else `~/.local/bin` (`SPLASH_BIN_DIR` chooses), and removes older versions. It
refuses to replace a `splash` command it did not write, and to switch versions
while a server runs. Running it again upgrades; installed models stay. To try
an archive before uploading it, serve `dist/` (`python3 -m http.server`) and
run the installer with `SPLASH_BASE_URL` naming that server, `SPLASH_VERSION`
and any `SPLASH_TOKEN`.
