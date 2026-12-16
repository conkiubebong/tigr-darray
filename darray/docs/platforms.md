# Platforms

[`update.json`](../../update.json) lists the verified install targets of the latest release.

The repository workflow [`release.yml`](../../.github/workflows/release.yml) packs the module and builds the order, FFT, matrix, matrix-product, reduction, linear algebra and NPY test drivers for all six targets. It runs those drivers on Windows x64, Linux x64, macOS x64 and macOS arm64. The Android executables are available in the CI artifact for separate device checks. See [Testing](testing.md) for the full local suite.

The `daomai install` instructions in [Install and build](install.md) are given for Windows x64 and Linux x64.

The two links above work in the source repository; `update.json` and the workflow are not part of the release ZIP.
