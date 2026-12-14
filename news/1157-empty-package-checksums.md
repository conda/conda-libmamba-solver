### Bug fixes

* Don't record empty `md5` and `sha256` checksums for packages whose repodata has none. libmamba reports a missing checksum as `""`, and conda wrote that to `repodata_record.json` and `conda-meta`, where conda-rattler-solver rejects it as an invalid digest. (conda/conda#17100 via #1157)
