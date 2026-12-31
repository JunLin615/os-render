# Publishing os-render

[Release](../workflows/release.yml) builds one source distribution, then builds
the wheel from it. The job checks the metadata, licensing, Python sources and
packaged resources. A separate job verifies the digests and installs the wheel
without a source checkout. Only the final publish job receives an OIDC token.
It checks the same digests again without running project code.

1. Match the version in `pyproject.toml`, `uv.lock` and the runtime. Check the
   pull request build and the [headless tests](../workflows/core.yml).
2. After merging, run `gh workflow run release.yml --ref main -f tag=v0.3.3`
   with the intended version. A manual run checks the existing tag or, if it
   does not yet exist, the selected commit on main. Review the commit in the
   summary and the SHA-256 values in the `candidate` artifact's `identity.json`.
3. Tag that exact commit and publish a final GitHub release for the tag.
   The release event builds and verifies the tagged commit, then publishes via
   the GitHub `pypi` environment and PyPI Trusted Publishing. The GitHub
   environment allows version tags. Pull requests, manual runs and GitHub
   prereleases cannot publish through this workflow.
4. Match PyPI's two file digests to `identity.json` from the **release run**.
   Attach that run's wheel, source archive and checksums to the GitHub release.
   Verify a fresh installation from the public index.

The build and check requirements pin the release tools and accepted hashes.
Update them deliberately when upgrading build tools. The runtime dependencies
are specified separately in `pyproject.toml`.
