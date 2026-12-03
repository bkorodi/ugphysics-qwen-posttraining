## UGPhysics
| Model | Strict rule | Earlier review | Claude blind review | Unscorable | Claude common subset |
| --- | --- | --- | --- | --- | --- |
| Released, thinking off | 79/500 | 138/479 | 146/500 | 9 | 146/475 |
| Released, thinking on | 43/500 | 89/500 | 148/500 | 16 | 148/475 |
| Rank-64 SFT at 0.5 | 100/500 | 166/500 | 180/500 | 12 | 179/475 |
| SFT + FLA GRPO at 1.0 | 110/500 | 185/500 | 190/500 | 8 | 189/475 |

| Model | Agreement | Comparable | Claude only correct | Earlier only correct |
| --- | --- | --- | --- | --- |
| Released, thinking off | 427 | 471 | 24 | 20 |
| Released, thinking on | 410 | 484 | 67 | 7 |
| Rank-64 SFT at 0.5 | 445 | 488 | 30 | 13 |
| SFT + FLA GRPO at 1.0 | 467 | 492 | 16 | 9 |

| Comparison | Review | Comparable pairs | Later wins | Earlier wins | Exact paired p |
| --- | --- | --- | --- | --- | --- |
| Released off to on | Earlier | 479 | 26 | 77 | 4.945e-07 |
| Released off to on | Claude | 480 | 52 | 50 | 0.9212 |
| Released on to SFT | Earlier | 500 | 91 | 14 | 5.322e-15 |
| Released on to SFT | Claude | 481 | 62 | 31 | 0.001713 |
| SFT to GRPO | Earlier | 500 | 54 | 35 | 0.05578 |
| SFT to GRPO | Claude | 484 | 50 | 40 | 0.3428 |

## Transfer benchmarks
| Model | MATH500 | ARC-Challenge |
| --- | --- | --- |
| Released, thinking off | 314/500 | 404/500 |
| Released, thinking on | 285/500 | 375/500 |
| Rank-16 SFT at 0.5 | 375/500 | 437/500 |
| Rank-64 SFT at 0.5 | 384/500 | 446/500 |
| SFT + FLA GRPO at 1.0 | 369/500 | 442/500 |

## Additional UGPhysics variants
| Model | Strict rule | Earlier review |
| --- | --- | --- |
| long_cap_epoch1 | 102/500 | 183/500 |
| short_cap_epoch1_half | 97/500 | 178/500 |
| short_cap_epoch2_full | 94/500 | 179/500 |

## SFT adapter strength and earlier 2K evaluation
| Model | Strength | Answer cap | Strict rule | Earlier review | Cap hits |
| --- | --- | --- | --- | --- | --- |
| Rank-16 SFT | 0.25 | 4096 | 53/500 | 99/500 | 421 |
| Rank-16 SFT | 0.5 | 4096 | 104/500 | 168/500 | 177 |
| Rank-16 SFT | 0.75 | 4096 | 75/500 | 151/500 | 114 |
| Rank-64 SFT | 0.5 | 4096 | 100/500 | 166/500 | 153 |
| Released | - | 2048 | 38/500 | 71/500 | 457 |
| Rank-16 SFT | 1.0 | 2048 | 39/500 | 108/500 | 102 |
| Rank-64 SFT | 1.0 | 2048 | 42/500 | 103/500 | 110 |

