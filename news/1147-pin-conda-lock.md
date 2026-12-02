### Other

* Pin `conda-lock` to 4 or newer in the test requirements. The 2.x builds vendor a lark that imports `sre_parse`, which Python 3.15 removed. (#1147 via #1149)
