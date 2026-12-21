# Legacy checkpoints (trained with the complex-gradient bug)

Every checkpoint below was trained **before** the fix to `src/noda/models/train.py` that
conjugates complex gradients. The imaginary parts of their spectral weights were updated in
the wrong direction. They are kept for reproducing legacy results and must be reported as
legacy whenever they are used. They are not committed to git; the hashes identify them.

New training runs must write to a different folder (`paths.model_dir=...`), so that these
files are not overwritten.

| File in `checkpoints/` | Modified | SHA-256 |
|---|---|---|
| `fno_seed0_best.eqx` | 2026-08-01 | `804448319305971194cae056892562ae77c96207db5be49fc60d389ce38d6f59` |
| `fno_seed0_best_run1_broken.eqx` | 2026-07-31 | `523bc13c8331fc5b37e0448a6193a12ea5979a10f412e48586c527984ca3438c` |
| `fno_seed0_latest.eqx` | 2026-08-01 | `026e3dc30bf053493ef1f47d08984e031140d82b7437a1d6c64dc883a3a07615` |
| `fno_seed1_best.eqx` | 2026-08-04 | `7dfa72c058db8c59975a92aacb72b7b7df6bb4b7e4354f04ce0065ec116f212d` |
| `fno_seed1_latest.eqx` | 2026-08-04 | `739aba7495dc2c55e36b286bea2a4de5aa294614b3ce867f37babc44af72047c` |
| `fno_seed2_best.eqx` | 2026-08-04 | `45be7afc4824f8f172ab383d4511cf655a1fc7cd2e7375a8450006a407923383` |
| `fno_seed2_latest.eqx` | 2026-08-04 | `2cce8e94200111c9a70e737e607da982a45f357dbb42cb364225d1158f61e8a6` |
| `fno_seed3_best.eqx` | 2026-08-04 | `1d0bc469da064949fcdcd6332243feb4a7240ec2c59aae39e14b4e90917eb157` |
| `fno_seed3_latest.eqx` | 2026-08-04 | `60c8225f97ff71c822f7b599a53318fd549e0895a13acbfb8f8ca9ab20f8346a` |
| `fno_seed4_best.eqx` | 2026-08-04 | `dfaa7d80a7286253ee0683364b64d6734e1d8ec75ff1239668232862f3eb66b8` |
| `fno_seed4_latest.eqx` | 2026-08-04 | `f1d4cea6476559959c07f1f2cba366a567911613050910fafe65453d4a6869dc` |
| `fno_seed5_best.eqx` | 2026-08-04 | `71feb79bf0b43b0178c6aa121eae665b97e396fbadf7194b072f76459f90c19f` |
| `fno_seed5_latest.eqx` | 2026-08-04 | `c58e18461153437cae9e267477ce60ee75ae63bcdbd8c4d3f63a440f18317994` |
| `fno_seed6_best.eqx` | 2026-08-04 | `fa522ebcdc02733018b0ee8b2c8ffc865856cf19478212bd11346a5b86a2c640` |
| `fno_seed6_latest.eqx` | 2026-08-04 | `0443a1760f2f560a438f18cbc4510bdfcb684a532ea56308b61ac821a2220184` |
| `fno_seed7_best.eqx` | 2026-08-04 | `d453391e98253bbe17a95d9c05624aed55c51eceb2a3b7b1e6563ac643e501f3` |
| `fno_seed7_latest.eqx` | 2026-08-04 | `1ab7918794e7edcd53b60d7a35bbdffd129a7a323af18e3c3de8dcd953f70fc4` |
