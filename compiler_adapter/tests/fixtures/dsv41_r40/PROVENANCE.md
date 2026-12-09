# DSv4.1 identity forward

`dsv41_identity_forward.py` was a byte-for-byte copy of nexusprof `origin/main` `5b3912e0` `tests/fixtures/dsv41_r40/dsv41_identity_forward.py` (last changed in `ff931820`, 2026-11-19): the r40 candidate whose forward calls the stock one, used to prove swap and restore on every rank. SHA-256 `92ca61c29ab114d27d1067f6a4e5a5b031b21b2f95a8aa783fb26bf24b0b5337`.

Copied unchanged from sonle5/nexus-compiler 4f9111b `tests/fixtures/dsv41_r40/` with the engine-control tests (#405).

sonle5/nexus-compiler#588 renamed the baseline attribute it reads from `_nexusprof_baseline_forward` to `_compiler_baseline_forward`; that one line is the only change. SHA-256 now `69e051238b6bfbe37f8d779f39d52213d220d7a691006082a71f091a6a16e1c0`.
