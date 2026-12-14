# Platforms

[`update.json`](../../update.json) lists these verified targets: `windows-x64`, `linux-x64`, `macos-x64`, `macos-arm64`, `android-arm64` and `android-armv7`.

The repository workflow [`order.yml`](../../.github/workflows/order.yml) packs the module and builds the order, FFT, matrix and matrix-product test drivers from the packed source for all six targets. It runs them on Windows x64, Linux x64, macOS x64 and macOS arm64. The workflow does not run the Android builds, and it does not include the array or view drivers (see [Testing](testing.md)).

The `daomai install` instructions in [Install and build](install.md) are given for Windows x64 and Linux x64.

The two links above work in the source repository; `update.json` and the workflow are not part of the release ZIP.
