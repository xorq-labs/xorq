# ADR-2872: Remove the git-annex catalog backend, with no transition

- **Status:** Accepted, supersedes [ADR-0009](0009-bucket-fileprefix-name-uuid-namespace.md)
- **Date:** 2027-01-01
- **Deciders:** dlovell
- **Related:** ADR-0003 (amended by this ADR), ADR-0009 (superseded by this ADR)

> **Supersedes [ADR-0009](0009-bucket-fileprefix-name-uuid-namespace.md).** ADR-0009 decided how an annex-backed S3 special remote lays out its bucket. With the git-annex backend gone there is no special remote and no bucket layout to decide. ADR-0003 is amended, not superseded: the `CatalogBackend` abstraction it introduced stays, and only its git-annex implementation goes.

## Context

ADR-0003 made git-annex optional by putting catalog storage behind a `CatalogBackend` abstraction (`python/xorq/catalog/backend.py`). The abstraction now has three implementations: `GitBackend` (archives as plain git blobs), `GitAnnexBackend` (archives tracked by git-annex, with optional special remotes), and `GitPointerBackend` (pointer files in git, archives in an external content store: directory, S3 or presigned HTTP; see `python/xorq/catalog/content_store.py`).

The git-annex backend costs more than the other two combined, and buys nothing the pointer backend does not:

- **Most catalog tests run three times.** The catalog suite's default `backend_type` fixture parametrizes over all three backends (`STORAGE_BACKENDS` in `python/xorq/catalog/tests/conftest.py`); a minority of modules and tests pin it to git. Annex is the only one that needs an external binary, so it has its own optional dependency (the `annex` extra in `pyproject.toml`) and its own CI shard (`.github/workflows/ci-test-catalog.yml`, partitioned on the `annex` pytest marker, with a step that checks the binary is installed because without it every annex test skips and the shard passes green).
- **Its push is broken.** `Catalog.push` pushes `main`, then the `git-annex` branch. On a catalog with a directory special remote and a git remote, pushing after an add is rejected on the `git-annex` branch with "fetch first", after the add's commit is made. The cause was not diagnosed.
- **Some tests run only on annex.** The `repo_cloned_bare` fixture in `python/xorq/catalog/tests/conftest.py` skips on every backend but annex, so the clone, push and pull tests built on it have never exercised the git or pointer backends.
- **Its public surface is large.** The `annex=` keyword on every `Catalog` constructor, the `AnnexConfig` hierarchy (`LOCAL_ANNEX`, `DirectoryRemoteConfig`, `RsyncRemoteConfig`, `S3RemoteConfig`), `Catalog.remote_config`, `set_remote_config` and `embed_readonly`, the `embed-readonly` CLI command, the `--env-file` and `--env-prefix` options that only resolve annex remotes, and three `.env.catalog.*` templates read only by the annex module.
- **Planned work would have to carry it.** The next storage refactor composes a `Catalog` from one git layer and a blob strategy. Keeping annex means designing an annex blob strategy, whose remote configuration lives on its own `git-annex` branch rather than in the catalog tree.

The lazy content fetch that ADR-0003 introduced annex for is what the pointer backend provides: metadata and pointers clone with the repository, and archives are fetched from the content store on demand.

## Decision drivers

- No known catalog uses the git-annex backend, so removing it strands no data.
- One fewer backend in the test matrix and one fewer external binary in CI and in the nix dev shell.
- The blob-strategy refactor should not have to design around annex.

## Decision

Remove the git-annex backend in one pull request: the annex module, `GitAnnexBackend`, every annex code path, option, command, template, test and build entry, and the user documentation that describes it. There is no shim: the names listed under Context are removed from the public API, not deprecated.

ADRs are records, not documentation of the current tree. Only ADR-0003 and ADR-0009, whose decisions are about annex, change status. Other ADRs that mention annex, such as ADR-0011 (one git remote per catalog) and ADR-2598 (drift detection), keep their text: their decisions do not depend on the annex backend, and what they say about it was true when they were accepted.

### No transition

The deciders know of no catalog that uses the git-annex backend. So there is:

- **no migration command** to convert an annex catalog to git or pointer storage,
- **no refusal guard** that detects annex artifacts in a repository and explains the removal; the pointer backend's existing check for git-annex artifacts goes with the rest of the annex code, and
- **no deprecation window** in which `annex=` warns before it fails.

### What stays

- The `CatalogBackend` abstraction and its two remaining implementations, `GitBackend` and `GitPointerBackend`. ADR-0003 is amended to say so.
- The `--gcs` option, with "annex remote" dropped from its help text.

### Tests

Tests whose subject is annex itself are deleted. Tests that pass `annex=` drop the argument. The `repo_cloned_bare` fixture is ported to a plain bare git clone, so the clone, push and pull tests built on it run on the git and pointer backends.

## Alternatives considered

### Fix the push and keep annex

Diagnose the `git-annex` branch rejection and keep the backend as one of three.

Rejected because:
- It keeps the extra CI shard, the external binary, and the three-way test matrix for a backend no catalog uses.
- The blob-strategy refactor would still have to design an annex strategy.

### Deprecate first, remove later

Warn on `annex=` for a release, then remove it.

Rejected because:
- A deprecation window protects existing users, and there are none to protect. It would keep the full maintenance cost for its whole length.

### Ship a migration command or a refusal guard

Add a command that converts an annex catalog to git or pointer storage, or a check that refuses an annex repository with a message naming this ADR.

Rejected because:
- There is no annex catalog to migrate. The code would be written and tested for no user, and would keep git-annex knowledge in the tree after the backend is gone.

## Consequences

### Positive

- The catalog test matrix drops from three backends to two, and the annex CI shard and its binary check go away.
- git-annex leaves the nix dev shell and the optional dependencies.
- The public catalog API loses the `annex=` keyword, the `AnnexConfig` hierarchy and the remote-config methods.
- The clone, push and pull tests that ran only on annex now exercise the backends people use.
- The blob-strategy refactor starts from two backends.

### Negative

- An annex catalog made before this change, if one exists, still opens, as a plain git catalog, and nothing names the removal. Archives already present in its working tree still read. In a fresh clone the archives are dangling git-annex symlinks, so reading an entry fails with a bare `FileNotFoundError`. The deciders accepted this on the basis that no such catalog exists.
- Code calling the removed names breaks on upgrade with no deprecation warning first.

## References

- [ADR-0003](0003-optional-git-annex-backend.md): the `CatalogBackend` abstraction, amended by this ADR.
- [ADR-0009](0009-bucket-fileprefix-name-uuid-namespace.md): the annex S3 bucket layout, superseded by this ADR.
