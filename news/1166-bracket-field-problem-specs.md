### Bug fixes

* Parse dependency specs with bracket fields, like `dep >=1.0,<2[build_number=">=2"]`, in libsolv problem messages instead of crashing with `Could not parse spec`. (#1165)
