# Install and build

On Windows x64 and Linux x64, install from a project directory:

```
daomai install tigr_darray
```

To install a particular version, add it as a suffix, for example `daomai install tigr-darray-0.1.2`.

For manual installation, extract the release ZIP into the project's `modules/` directory so that it contains `modules/darray/__init__.tg`. You can also pass a source checkout to DaoMai with `--path`.

## Build a program

Save an example from these pages as `main.tg`, then:

```
daomai build main.tg --strict --release -o main
```

On Windows use `-o main.exe`. For a portable DaoMai, add `--path` with the directory containing the executable and its bundled `rt/`.

## Ownership mode

The `darray` entry can be compiled in strict ownership mode. Programs that use [views](views.md) need DaoMai's shared ownership mode: build them without `--strict`.

See also [Platforms](platforms.md).
