# Davinci 1.3.1 against KLayout: the results

The numbers behind the [README](../README.md#results): the whole rule deck on public designs, deep (hierarchical) mode,
against KLayout 0.30.9. The CSV at the end holds the whole-deck comparison; the photonics and GPU tables are not in
it and carry their own source and method.

<!-- BEGIN generated:speedpic -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/speed-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="images/speed-light.svg">
  <img alt="Davinci 1.3.1 speed versus KLayout 0.30.9 per design, ranked, 12 cores each: IHP SG13G2 5.82 times faster as a geometric mean over 102 designs, range 1.15 to 18.31; GF180MCU 1.95 times faster as a geometric mean over 44 designs, range 0.85 to 2.28." src="images/speed-light.svg" width="100%">
</picture>
<!-- END generated:speedpic -->

<!-- BEGIN generated:memorypic -->
<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/memory-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="images/memory-light.svg">
  <img alt="Davinci 1.3.1 peak memory versus KLayout 0.30.9 per design, ranked: IHP SG13G2 9.12 times less as a geometric mean over 102 designs, range 1.03 to 57.86; GF180MCU 1.43 times less as a geometric mean over 44 designs, range 1.24 to 2.21." src="images/memory-light.svg" width="100%">
</picture>
<!-- END generated:memorypic -->

<!-- BEGIN generated:method -->
<sub>**Method.** Davinci 1.3.1, measured on the engine commit `b9e163bc` (the release's later engine commits change docs, tests, the version and text only, plus a fix: a property-constrained check against the nets of a layer the design does not draw answers instead of stopping the run; no run measured here stopped there), the IHP SG13G2 deck at `835c7f2`, the GF180MCU deck at `89e97ce`; deep (hierarchical) mode, the whole rule deck with the antenna deck (IHP SG13G2: `--table_jobs=12 --max_memory_gb=30 --antenna`; GF180MCU: `--variant=C --offgrid --density --mp=12 --max_memory_gb=10 --antenna`), one run per design. **KLayout 0.30.9**, deep mode, one tool at a time on 12 physical cores, from earlier runs: its time is its **longest deck part** (it runs its main, antenna and, for GF180MCU, density decks as separate parts), its peak memory its largest part's. **Machine:** an x86-64 virtual machine with 24 cores / 48 threads (3 × 8-core Intel Xeon, Skylake class) and 62 GiB of RAM. Davinci ran pinned to **12 physical cores**; 158 of the 159 designs on 12 cores ran in the packed setup: two lanes at the same time on the machine's two 12-core halves (each with its own cores, sharing the memory and the disk), each lane running its designs one after another; the other one alone (`FMD_QNC_merged_aes`). The four largest IHP SG13G2 designs also ran alone on all 48 CPUs (`--thr=48 --table_jobs=24 --max_memory_gb=50`). Peak memory: the whole process tree.</sub>
<!-- END generated:method -->

## Per PDK

KLayout 0.30.9 and Davinci 1.3.1 on 12 physical cores of the 24-core Xeon Skylake-class VM with 62 GiB RAM. Peak memory covers the whole process tree. A ratio above 1× means Davinci was faster or used less
memory; "summed" adds the times of the designs in the row.

<!-- BEGIN generated:summary -->
| PDK | designs | faster on | speed-up min · median · **geo. mean** · max | less memory min · median · **geo. mean** · max | KLayout 0.30.9, summed | Davinci 1.3.1, summed |
|---|---:|---:|---|---|---:|---:|
| GF180MCU | 44 | 43 of 44 | 0.85× · 2.04× · **1.95×** · 2.28× | 1.24× · 1.38× · **1.43×** · 2.21× | **9.7 h** | 5.2 h |
| IHP SG13G2 | 102 | 102 of 102 | 1.15× · 5.88× · **5.82×** · 18.3× | 1.03× · 9.95× · **9.12×** · 57.9× | **10.7 h** | 102.0 min |
<!-- END generated:summary -->

<!-- BEGIN generated:exclusions -->
The averages hold the 146 designs run on 12 cores whose KLayout run finished. Kept out: the four largest IHP SG13G2 designs (`FMD_QNC_06_tt_ihp25a_ae4d2f9e`, `FMD_QNC_tetrisc_top`, `basilisk`, `fortalesa_chip_final`; in their own table); 1 design KLayout did not finish (`FMD_QNC_OpenTestChip_R1`; in an "at least" table); and 8 designs whose KLayout main deck was run only in KLayout's thread mode, another setup than the other designs' (`FMD_QNC_04_160GHz_LNA`, `FMD_QNC_Arlet6502`, `FMD_QNC_Cascode_160GHz_LNA`, `FMD_QNC_Lumos`, `FMD_QNC_merged_aes`, `FMD_QNC_trident_esd_teststructures`, `MissMatch__FMD_QNC_final_layout`, `asicone_202508`; in the CSV without ratios).
<!-- END generated:exclusions -->

**Where Davinci is slower or uses more memory:**

KLayout 0.30.9 and Davinci 1.3.1 on 12 physical cores of the 24-core Xeon Skylake-class VM with 62 GiB RAM. Peak memory covers the whole process tree.

<!-- BEGIN generated:losses -->
| design | PDK | KLayout 0.30.9 | Davinci 1.3.1 | faster | less memory | reports vs KLayout |
|---|---|---:|---:|---:|---:|---|
| `caravel_180056c6` | GF180MCU | **16.6 min** · 17.7 GiB | 19.5 min · 9.6 GiB | 0.85× | 1.86× | differ only on known items: `MIM.3` (of 721 rules compared) |
<!-- END generated:losses -->

**The largest gains** (designs on which KLayout runs at least 5 minutes):

KLayout 0.30.9 and Davinci 1.3.1 on 12 physical cores of the 24-core Xeon Skylake-class VM with 62 GiB RAM. Peak memory covers the whole process tree.

<!-- BEGIN generated:gains -->
| design | PDK | KLayout 0.30.9 | Davinci 1.3.1 | faster | less memory | reports vs KLayout |
|---|---|---:|---:|---:|---:|---|
| `FMD_QNC_GbcUsb` | IHP SG13G2 | **7.1 min** · 7.5 GiB | 42 s · 1.8 GiB | 10.2× | 4.16× | agree on all 629 rules compared |
| `FMD_QNC_TTIHP0p3` | IHP SG13G2 | **14.2 min** · 8.6 GiB | 69 s · 3.3 GiB | 12.3× | 2.65× | agree on all 629 rules compared |
| `FMD_QNC_Cavaboris` | IHP SG13G2 | **21.2 min** · 11.5 GiB | 109 s · 4.1 GiB | 11.7× | 2.83× | agree on all 629 rules compared |
| `FMD_QNC_ocdcpro_poc` | IHP SG13G2 | **35.7 min** · 18.0 GiB | 3.0 min · 7.1 GiB | 11.7× | 2.55× | agree on all 629 rules compared |
| `FMD_QNC_OpenTestChip_R123` | IHP SG13G2 | **45.6 min** · 14.7 GiB | 2.9 min · 8.2 GiB | 15.9× | 1.79× | agree on all 645 rules compared |
| `FMD_QNC_TTIHP25b` | IHP SG13G2 | **115.3 min** · 20.7 GiB | 6.8 min · 13.8 GiB | 16.9× | 1.50× | agree on all 629 rules compared |
<!-- END generated:gains -->

**The weakest cases** (the smallest speed-ups):

KLayout 0.30.9 and Davinci 1.3.1 on 12 physical cores of the 24-core Xeon Skylake-class VM with 62 GiB RAM. Peak memory covers the whole process tree.

<!-- BEGIN generated:weakest -->
| design | PDK | KLayout 0.30.9 | Davinci 1.3.1 | faster | less memory | reports vs KLayout |
|---|---|---:|---:|---:|---:|---|
| `UHEE628_S2024_FILL` | IHP SG13G2 | **31 s** · 4.1 GiB | 27 s · 0.4 GiB | 1.15× | 10.8× | agree on all 642 rules compared |
| `caravel_18006106` | GF180MCU | **14.0 min** · 13.4 GiB | 8.4 min · 8.5 GiB | 1.66× | 1.57× | differ only on known items: `MIM.3` (of 724 rules compared) |
| `caravel_18100004` | GF180MCU | **15.7 min** · 12.2 GiB | 11.9 min · 9.7 GiB | 1.31× | 1.26× | differ only on known items: `MIM.10`, `MIM.2`, `MIM.3`, `MIM.9` (of 718 rules compared) |
| `caravel_180056c6` | GF180MCU | **16.6 min** · 17.7 GiB | 19.5 min · 9.6 GiB | 0.85× | 1.86× | differ only on known items: `MIM.3` (of 721 rules compared) |
| `caravel_180045d6` | GF180MCU | **26.7 min** · 21.2 GiB | 18.7 min · 9.8 GiB | 1.43× | 2.16× | differ only on known items: `MIM.3` (of 719 rules compared) |
| `caravel_1800ff8e` | GF180MCU | **35.6 min** · 28.7 GiB | 26.4 min · 13.0 GiB | 1.35× | 2.21× | differ only on known items: `MIM.3` (of 723 rules compared) |
<!-- END generated:weakest -->

**Small designs** (KLayout under 120 s; included in the averages above):

KLayout 0.30.9 and Davinci 1.3.1 on 12 physical cores of the 24-core Xeon Skylake-class VM with 62 GiB RAM. Peak memory covers the whole process tree.

<!-- BEGIN generated:small -->
<details>
<summary>75 designs (IHP SG13G2 75, GF180MCU 0)</summary>

| design | PDK | KLayout 0.30.9 | Davinci 1.3.1 | faster | less memory | reports vs KLayout |
|---|---|---:|---:|---:|---:|---|
| `biasgen` | IHP SG13G2 | **14 s** · 3.4 GiB | 3 s · 0.1 GiB | 5.47× | 57.2× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `SRAMBlocksTest_filled_xor` | IHP SG13G2 | **14 s** · 3.5 GiB | 3 s · 0.1 GiB | 5.29× | 57.8× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `nmos_current_mirror` | IHP SG13G2 | **14 s** · 3.4 GiB | 2 s · 0.1 GiB | 5.72× | 57.5× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `pmos_ss` | IHP SG13G2 | **14 s** · 3.4 GiB | 2 s · 0.1 GiB | 5.88× | 57.2× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `rcomp` | IHP SG13G2 | **14 s** · 3.4 GiB | 2 s · 0.1 GiB | 5.83× | 57.5× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `test_layout` | IHP SG13G2 | **14 s** · 3.5 GiB | 3 s · 0.1 GiB | 4.64× | 49.3× | agree on all 638 rules compared |
| `nmos_diffpar` | IHP SG13G2 | **14 s** · 3.4 GiB | 2 s · 0.1 GiB | 5.81× | 57.5× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `shifter` | IHP SG13G2 | **14 s** · 3.4 GiB | 2 s · 0.1 GiB | 5.95× | 56.9× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `pmos_current_mirror` | IHP SG13G2 | **14 s** · 3.5 GiB | 2 s · 0.1 GiB | 5.82× | 57.6× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `shifter_down` | IHP SG13G2 | **14 s** · 3.5 GiB | 2 s · 0.1 GiB | 5.95× | 57.6× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `ldo_binary` | IHP SG13G2 | **14 s** · 3.4 GiB | 3 s · 0.1 GiB | 5.24× | 57.3× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `ldo_control` | IHP SG13G2 | **14 s** · 3.4 GiB | 3 s · 0.1 GiB | 5.36× | 57.5× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `rdiv` | IHP SG13G2 | **14 s** · 3.4 GiB | 2 s · 0.1 GiB | 6.00× | 57.4× | differ only on known items: `GFil.g` (of 637 rules compared) |
| `ldo_1v2` | IHP SG13G2 | **14 s** · 3.4 GiB | 3 s · 0.1 GiB | 5.34× | 57.3× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `ccomp` | IHP SG13G2 | **14 s** · 3.5 GiB | 3 s · 0.1 GiB | 5.44× | 57.5× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `OTA` | IHP SG13G2 | **15 s** · 3.5 GiB | 3 s · 0.1 GiB | 5.03× | 57.5× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `ldo_binary_top` | IHP SG13G2 | **15 s** · 3.5 GiB | 3 s · 0.1 GiB | 5.09× | 57.9× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `OPEN_TEST_nofill` | IHP SG13G2 | **15 s** · 3.5 GiB | 4 s · 0.1 GiB | 4.24× | 49.8× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `pass_transistor` | IHP SG13G2 | **16 s** · 3.5 GiB | 3 s · 0.1 GiB | 5.85× | 26.6× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `IOPadAnalogGuardLayer` | IHP SG13G2 | **17 s** · 3.5 GiB | 3 s · 0.1 GiB | 6.27× | 24.8× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_HBT_ACT_L_DUAL` | IHP SG13G2 | **18 s** · 3.4 GiB | 3 s · 0.1 GiB | 5.54× | 22.9× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_HBT_RO90` | IHP SG13G2 | **19 s** · 3.4 GiB | 3 s · 0.1 GiB | 5.94× | 22.9× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_HBT_ACT_L` | IHP SG13G2 | **20 s** · 3.4 GiB | 3 s · 0.1 GiB | 6.17× | 24.6× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_OTA_TIA` | IHP SG13G2 | **20 s** · 3.4 GiB | 3 s · 0.2 GiB | 5.75× | 16.9× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_03a_DC_to_130_GHz_TIA_Design` | IHP SG13G2 | **20 s** · 3.5 GiB | 4 s · 0.3 GiB | 4.71× | 12.8× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_15_WeakInvBGR` | IHP SG13G2 | **21 s** · 3.4 GiB | 5 s · 0.2 GiB | 4.41× | 16.1× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `LDO_without_cc` | IHP SG13G2 | **21 s** · 3.5 GiB | 6 s · 0.2 GiB | 3.30× | 13.9× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `LDO` | IHP SG13G2 | **21 s** · 3.5 GiB | 6 s · 0.2 GiB | 3.38× | 14.4× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_PLL_3BIT_DIV` | IHP SG13G2 | **21 s** · 3.4 GiB | 3 s · 0.1 GiB | 6.49× | 22.7× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_03b_2nd_Design_3_Stage` | IHP SG13G2 | **22 s** · 3.4 GiB | 5 s · 0.3 GiB | 4.77× | 10.7× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_HBT_AMP2_v3_filled` | IHP SG13G2 | **22 s** · 3.4 GiB | 3 s · 0.1 GiB | 6.71× | 22.9× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_HBT_DiV_mmW` | IHP SG13G2 | **22 s** · 3.4 GiB | 4 s · 0.2 GiB | 5.62× | 15.5× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_MOS_VCO_LC_141_filled` | IHP SG13G2 | **22 s** · 3.4 GiB | 4 s · 0.2 GiB | 5.88× | 18.0× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_207GHz_LNA` | IHP SG13G2 | **22 s** · 3.5 GiB | 4 s · 0.2 GiB | 6.21× | 17.6× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_TIA_CASCODE` | IHP SG13G2 | **23 s** · 3.4 GiB | 4 s · 0.2 GiB | 6.26× | 15.5× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_07b_23dBm_Psat_four_way_power_amp_180GHz` | IHP SG13G2 | **24 s** · 3.5 GiB | 4 s · 0.3 GiB | 5.47× | 11.0× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_OPEN_TEST` | IHP SG13G2 | **24 s** · 3.5 GiB | 4 s · 0.2 GiB | 5.57× | 14.6× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_7_D_BAND_PD` | IHP SG13G2 | **24 s** · 3.5 GiB | 6 s · 0.3 GiB | 4.18× | 9.87× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_HBT_AMP_EH_v1_filled` | IHP SG13G2 | **25 s** · 3.4 GiB | 3 s · 0.2 GiB | 7.12× | 21.2× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_07a_20dBm_Psat_two_way_power_amp_180GHz` | IHP SG13G2 | **25 s** · 3.4 GiB | 5 s · 0.3 GiB | 5.05× | 11.5× | differ only on known items: `M1.e` (of 629 rules compared) |
| `FMD_QNC_60_GHZ_LA` | IHP SG13G2 | **26 s** · 3.4 GiB | 4 s · 0.3 GiB | 6.36× | 11.9× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_00_40_GHz_Low_Noise_TIA` | IHP SG13G2 | **26 s** · 3.4 GiB | 4 s · 0.2 GiB | 7.00× | 16.4× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_UWB_Pulse_Generator` | IHP SG13G2 | **27 s** · 3.4 GiB | 3 s · 0.2 GiB | 8.21× | 17.7× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_ota_decoup` | IHP SG13G2 | **28 s** · 3.5 GiB | 4 s · 0.3 GiB | 6.17× | 10.0× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_2a_Tricode_DA` | IHP SG13G2 | **28 s** · 3.6 GiB | 5 s · 0.4 GiB | 5.18× | 9.60× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_foldedcascode` | IHP SG13G2 | **29 s** · 3.5 GiB | 4 s · 0.3 GiB | 6.41× | 10.1× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_140GHz_Oscillator` | IHP SG13G2 | **29 s** · 3.5 GiB | 4 s · 0.2 GiB | 7.70× | 16.4× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_01_97_GHZ_LINEAR_TIA` | IHP SG13G2 | **29 s** · 3.4 GiB | 4 s · 0.2 GiB | 7.72× | 15.6× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_2b_Quadcode_DA` | IHP SG13G2 | **30 s** · 3.6 GiB | 7 s · 0.5 GiB | 4.66× | 7.48× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_W_Band_BM_IC` | IHP SG13G2 | **30 s** · 3.6 GiB | 4 s · 0.3 GiB | 7.00× | 11.5× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_Quadcode_Doubler` | IHP SG13G2 | **31 s** · 3.4 GiB | 5 s · 0.4 GiB | 5.65× | 9.58× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `UHEE628_S2024_FILL` | IHP SG13G2 | **31 s** · 4.1 GiB | 27 s · 0.4 GiB | 1.15× | 10.8× | agree on all 642 rules compared |
| `FMD_QNC_D_Band_PA` | IHP SG13G2 | **34 s** · 3.4 GiB | 6 s · 0.4 GiB | 5.47× | 7.80× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_Cascode_Doubler` | IHP SG13G2 | **35 s** · 3.5 GiB | 5 s · 0.3 GiB | 6.89× | 10.7× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_amps_filled` | IHP SG13G2 | **40 s** · 3.6 GiB | 6 s · 0.3 GiB | 6.92× | 11.6× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_Stacked_180GHz_PA` | IHP SG13G2 | **40 s** · 3.5 GiB | 9 s · 0.5 GiB | 4.58× | 7.07× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_60_ghz_mpa_filled` | IHP SG13G2 | **43 s** · 3.7 GiB | 5 s · 0.4 GiB | 8.44× | 10.3× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_10_8way_PA_180G` | IHP SG13G2 | **45 s** · 3.5 GiB | 16 s · 0.8 GiB | 2.91× | 4.63× | differ only on known items: `topmetal2_drw_Angle45` (of 629 rules compared) |
| `FMD_QNC_16_Mixer5GHz` | IHP SG13G2 | **53 s** · 3.7 GiB | 10 s · 0.6 GiB | 5.12× | 5.94× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_CryoChip` | IHP SG13G2 | **54 s** · 3.5 GiB | 25 s · 0.6 GiB | 2.15× | 5.90× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_19_VCO` | IHP SG13G2 | **60 s** · 3.7 GiB | 11 s · 0.5 GiB | 5.31× | 7.51× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_UpConverter_5GHz` | IHP SG13G2 | **60 s** · 3.5 GiB | 8 s · 0.5 GiB | 7.52× | 7.50× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_mmW_detector` | IHP SG13G2 | **60 s** · 4.0 GiB | 36 s · 1.0 GiB | 1.66× | 4.12× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_10_gps_lns_fill` | IHP SG13G2 | **65 s** · 3.6 GiB | 13 s · 0.7 GiB | 5.20× | 5.54× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_FLDO-integration` | IHP SG13G2 | **70 s** · 4.3 GiB | 10 s · 2.2 GiB | 7.15× | 1.92× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_HIGH_SPEED_TIA` | IHP SG13G2 | **72 s** · 3.6 GiB | 8 s · 0.4 GiB | 9.59× | 8.09× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `padframe` | IHP SG13G2 | **73 s** · 4.4 GiB | 10 s · 1.9 GiB | 7.32× | 2.36× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_FLDO` | IHP SG13G2 | **73 s** · 4.4 GiB | 11 s · 1.9 GiB | 6.75× | 2.23× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_D_Band_Phase_Shifter` | IHP SG13G2 | **76 s** · 3.7 GiB | 14 s · 0.5 GiB | 5.49× | 6.84× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_14__active_inductor_VCOs_MOS__3` | IHP SG13G2 | **76 s** · 4.5 GiB | 11 s · 1.7 GiB | 6.98× | 2.65× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_mWATTBAT` | IHP SG13G2 | **79 s** · 3.7 GiB | 27 s · 1.4 GiB | 2.91× | 2.65× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_ROTest24_1` | IHP SG13G2 | **85 s** · 5.2 GiB | 13 s · 1.1 GiB | 6.59× | 4.55× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `UHEE628_S2024` | IHP SG13G2 | **90 s** · 4.3 GiB | 30 s · 1.3 GiB | 3.00× | 3.28× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_SG13G2Top` | IHP SG13G2 | **90 s** · 4.2 GiB | 12 s · 1.0 GiB | 7.37× | 4.34× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |
| `FMD_QNC_05_SG13G2Top` | IHP SG13G2 | **109 s** · 4.8 GiB | 14 s · 1.8 GiB | 7.83× | 2.59× | agree on the rules compared in an earlier byte-identical report (rule count not recorded) |

</details>
<!-- END generated:small -->

<sub>Time · peak memory per tool.</sub>

## Where KLayout did not finish

KLayout 0.30.9 stopped at the limits its runs were given (a time limit, or the memory it was given), so its time and memory
here are what it had used when it stopped: **lower bounds**, and the ratios are "at least".

KLayout 0.30.9 and Davinci 1.3.1 on 12 physical cores of the 24-core Xeon Skylake-class VM with 62 GiB RAM. Peak memory covers the whole process tree.

<!-- BEGIN generated:unfinished -->
| design | PDK | Davinci CPUs | KLayout 0.30.9 (12 physical cores): what stopped it | KLayout, at least | Davinci 1.3.1 | faster, at least | less memory, at least |
|---|---|---:|---|---:|---:|---:|---:|
| `FMD_QNC_OpenTestChip_R1` | IHP SG13G2 | 12 | antenna hit its time limit (2,498 s) | **41.6 min** · 13.7 GiB | 3.0 min · 8.2 GiB | 14.0× | 1.67× |
| `FMD_QNC_06_tt_ihp25a_ae4d2f9e` | IHP SG13G2 | 12 | antenna hit the 12-h limit at 12.0 h | **12.0 h** · 43.1 GiB | 29.8 min · 30.4 GiB | 24.1× | 1.41× |
| `FMD_QNC_tetrisc_top` | IHP SG13G2 | 12 | main deck hit the 12-h limit at 12.0 h | **12.0 h** · 45.8 GiB | 67.7 min · 30.6 GiB | 10.6× | 1.49× |
| `basilisk` | IHP SG13G2 | 12 | main deck hit the 12-h limit at 12.0 h, antenna out of memory at 4.7 h | **12.0 h** · 51.0 GiB | 83.9 min · 32.8 GiB | 8.58× | 1.55× |

<sub>KLayout: 12 physical cores, one tool at a time. Davinci: the CPU count in the table; the four largest designs' 48-CPU runs are in their own table.</sub>
<!-- END generated:unfinished -->

## The four largest IHP SG13G2 designs: 12 cores and 48 CPUs

<!-- BEGIN generated:big4_def -->
The four IHP SG13G2 designs of this run with the largest KLayout 0.30.9 peak memory: 43.1–51.0 GiB, at least that much where KLayout did not finish; the next largest is `FMD_QNC_02_tt_ihp0p2_d6e9a179` at 31.5 GiB. Where KLayout ran a deck part more than once without finishing, its time and peak here are the longest time and the largest peak recorded over those attempts (or the time limit the run hit): lower bounds.
<!-- END generated:big4_def -->

Run on 12 physical cores in the packed setup like the other designs, and again alone on all 48 CPUs of the machine.
KLayout 0.30.9 used 12 physical cores of the 24-core Xeon Skylake-class VM with 62 GiB RAM. Peak memory covers the whole process tree. These designs are kept out of the averages above.

<!-- BEGIN generated:big4 -->
| design | KLayout 0.30.9 (12 cores) | Davinci 1.3.1, 12 cores | faster · less memory | Davinci 1.3.1, 48 CPUs | faster · less memory | reports vs KLayout |
|---|---:|---:|---:|---:|---:|---|
| `fortalesa_chip_final` | **85.4 min** · 44.0 GiB | 16.3 min · 22.3 GiB | 5.23× · 1.98× | 8.0 min · 38.8 GiB | 10.7× · 1.13× | agree on all 629 rules compared |
| `FMD_QNC_06_tt_ihp25a_ae4d2f9e` | **at least 12.0 h** · at least 43.1 GiB | 29.8 min · 30.4 GiB | at least 24.1× · at least 1.41× | 15.3 min · 47.5 GiB | at least 46.9× · at least 0.90× | KLayout's main deck only (its antenna deck did not finish): agree on all 629 rules compared (the 1.3.1 report is byte-identical to the Davinci report previously compared against that KLayout part) |
| `FMD_QNC_tetrisc_top` | **at least 12.0 h** · at least 45.8 GiB | 67.7 min · 30.6 GiB | at least 10.6× · at least 1.49× | 34.1 min · 47.7 GiB | at least 21.1× · at least 0.96× | KLayout's antenna deck only (its main deck did not finish): agree on all 629 rules compared (the 1.3.1 report is byte-identical to the Davinci report previously compared against that KLayout part); 7 rules that only Davinci's report holds are not compared |
| `basilisk` | **at least 12.0 h** · at least 51.0 GiB | 83.9 min · 32.8 GiB | at least 8.58× · at least 1.55× | 45.6 min · 49.1 GiB | at least 15.7× · at least 1.03× | not compared: no KLayout deck part finished |
<!-- END generated:big4 -->

## Correctness: the reports compared with KLayout

Davinci's reports are compared rule by rule with KLayout 0.30.9's report on the same design, where KLayout finished
(KLayout 0.30.10 to 0.30.12 report a false `separation` marker on an unmerged input, so 0.30.9 is the reference).

<!-- BEGIN generated:gates -->
| PDK | designs | agree with KLayout 0.30.9 on every rule compared | differ only on known items | no complete KLayout report (below) | differ on other rules | rules compared per design, where recorded |
|---|---:|---:|---:|---:|---:|---|
| IHP SG13G2 | 115 | 108 | 3 | 4 | 0 | 629–645 (33 of 111 designs) |
| GF180MCU | 44 | 0 | 44 | 0 | 0 | 718–724 (44 of 44 designs) |

The reports of the 111 IHP SG13G2 and 44 GF180MCU designs that have a complete KLayout 0.30.9 report are compared with it rule by rule. Where a verdict was carried over from an earlier byte-identical report of the same design, that comparison's rule count is used; for some such designs it was not recorded.

Where a KLayout deck part finished, the 1.3.1 report is byte-identical to the Davinci report previously compared with that part. The 12-core and 48-CPU Davinci reports also match where both ran.

| design | completed KLayout part | comparison with that part |
|---|---|---|
| `FMD_QNC_06_tt_ihp25a_ae4d2f9e` | main | all 629 rules compared agreed |
| `FMD_QNC_OpenTestChip_R1` | main | all 644 rules compared agreed. The comparison excluded 15 rules present only in Davinci's report |
| `FMD_QNC_tetrisc_top` | antenna | all 629 rules compared agreed. The comparison excluded 7 rules present only in Davinci's report |
| `basilisk` | none | no rules could be compared |
<!-- END generated:gates -->

The known differences:

<!-- BEGIN generated:known -->
| PDK | rule | designs in this run | what differs, and why |
|---|---|---:|---|
| GF180MCU | `MIM.3` | 44 | KLayout's parallel mode (`--mp`) runs the option-A MIM table on a variant-C chip; KLayout's thread mode reports what Davinci reports |
| IHP SG13G2 | `M1.e` | 1 | KLayout's deep mode reports one marker more than its flat mode; Davinci reports what KLayout's flat mode reports |
| IHP SG13G2 | `GFil.g` | 1 | three coincident placements of one array: KLayout's deep mode counts the area three times, its flat mode and Davinci once |
| IHP SG13G2 | `topmetal2_drw_Angle45` | 1 | KLayout snap-rounds a sloped edge through a vertex of another shape lying within 1 dbu; Davinci keeps the vertex |
| GF180MCU | `MIM.2` | 1 | the same cause as `MIM.3` |
| GF180MCU | `MIM.9` | 1 | the same cause as `MIM.3` |
| GF180MCU | `MIM.10` | 1 | the same cause as `MIM.3` |

Known items that no design of this run shows: `CntB.a` (IHP SG13G2: checked by Davinci's deck; KLayout's standard IHP SG13G2 run does not check it, so these markers have no KLayout counterpart).
<!-- END generated:known -->

## Photonics: the merged layers compared with KLayout

108 photonics designs (curved and all-angle shapes): each design's layers merged by Davinci 1.3.1 and by KLayout 0.30.9 in deep
mode (`merged()`), and the two compared, in one process per design under a 12 GiB memory and a 1-hour time limit.
"Within 1 dbu" means the two results differ only by slivers at most 1 database unit wide.

<!-- BEGIN generated:photonics -->
| designs | identical (exact) | within 1 dbu | differ by more | not checked inside the limits |
|---:|---:|---:|---:|---|
| 108 | 60 | 44 | 0 | 4: design 57 (the 1 h limit); design 73 (the 12 GiB limit); design 95 (the 12 GiB limit); design 108 (the 12 GiB limit) |

<sub>**Source and method.** One check per design on the release's product code (`b9e163bc`) on the machine above: each layer of the design read in deep mode and merged by Davinci 1.3.1 and by KLayout 0.30.9 (`merged()`), both flattened and compared, in one process per design under a 12 GiB memory and a 1-hour limit; 104 designs compared, 1–17 layers each, 855 layers in all. A comparison of the merged layers, not a deck run; not in the CSV.</sub>
<!-- END generated:photonics -->

## Photonics and quantum: the photonics deck against KLayout

We ran the shipped photonics deck on 18 combinations of input file and layer
pair across 16 named designs. Davinci 1.3.1 and KLayout 0.30.9 each used 12
physical cores of the 24-core Xeon Skylake-class VM with 62 GiB RAM. The table
is sorted by KLayout time and gives peak memory for the whole process tree.

<!-- BEGIN generated:photdeck -->
Davinci was faster in all 18 cases, **4.24× as a geometric mean** (2.10× to 5.83×), and used less memory in all 18, **5.35× less** (1.02× to 6.89×). Each case has equal weight in both means, including all three cases for the education kit. Seven cases agreed on all 40 rules. In the remaining cases, 36 to 39 rules agreed.

| design | kind | from | layers (primary · secondary) | KLayout 0.30.9 time · peak | Davinci 1.3.1 time · peak | Davinci faster · less memory | rules agreeing with KLayout |
|---|---|---|---|---:|---:|---:|---|
| `airbridge_array` | quantum | [gdsfactory quantum-RF PDK](https://github.com/gdsfactory/quantum-rf-pdk) | 10/0 · 10/1 | **2.75 s** · 251 MiB | 0.73 s · 37 MiB | 3.78× · 6.81× | 40 of 40 |
| `QCD3` (junctions) | quantum | [KQCircuits](https://github.com/iqm-finland/KQCircuits) | 136/1 · 133/1 | **2.84 s** · 251 MiB | 0.57 s · 37 MiB | 5.00× · 6.81× | 40 of 40 |
| `QCD2` (junctions) | quantum | [KQCircuits](https://github.com/iqm-finland/KQCircuits) | 136/1 · 133/1 | **2.96 s** · 251 MiB | 0.62 s · 37 MiB | 4.79× · 6.81× | 40 of 40 |
| `fluxonium_with_bbox` | quantum | [gdsfactory quantum-RF PDK](https://github.com/gdsfactory/quantum-rf-pdk) | 25/0 · 1/0 | **2.96 s** · 254 MiB | 0.64 s · 37 MiB | 4.64× · 6.89× | 39 of 40 (`PH.SZ4` differs) |
| `font_polygons` | quantum | [KQCircuits](https://github.com/iqm-finland/KQCircuits) | 129/1 · 129/1 | **2.97 s** · 254 MiB | 0.62 s · 37 MiB | 4.76× · 6.89× | 40 of 40 |
| `QCD1` (junctions) | quantum | [KQCircuits](https://github.com/iqm-finland/KQCircuits) | 136/1 · 133/1 | **2.97 s** · 253 MiB | 0.57 s · 37 MiB | 5.17× · 6.86× | 40 of 40 |
| `tutorial` | quantum | [KQCircuits](https://github.com/iqm-finland/KQCircuits) | 130/1 · 134/1 | **3.14 s** · 260 MiB | 0.76 s · 47 MiB | 4.11× · 5.52× | 38 of 40 (`PH.SZ3`, `PH.SZ4` differ) |
| `si220_ring_single_heater` | photonics | [gdsfactory UBC PDK](https://github.com/gdsfactory/ubc) | 1/0 · 11/0 | **3.16 s** · 259 MiB | 0.75 s · 38 MiB | 4.21× · 6.84× | 39 of 40 (`PH.SZ4` differs) |
| `double_pad_transmon_with_resonator_and_probeline` | quantum | [gdsfactory quantum-RF PDK](https://github.com/gdsfactory/quantum-rf-pdk) | 1/1 · 102/0 | **3.40 s** · 275 MiB | 0.91 s · 46 MiB | 3.72× · 5.98× | 38 of 40 (`PH.ANGW`, `PH.SZ3` differ) |
| `squid_junction` | quantum | [gdsfactory quantum-RF PDK](https://github.com/gdsfactory/quantum-rf-pdk) | 20/0 · 20/1 | **3.44 s** · 267 MiB | 0.75 s · 40 MiB | 4.58× · 6.69× | 40 of 40 |
| `flipmon_with_resonator_and_probeline` | quantum | [gdsfactory quantum-RF PDK](https://github.com/gdsfactory/quantum-rf-pdk) | 1/1 · 1/0 | **3.58 s** · 272 MiB | 0.97 s · 47 MiB | 3.70× · 5.78× | 36 of 40 (`PH.ANGW`, `PH.OUTS`, `PH.SZ3`, `PH.SZ4` differ) |
| `unimon_coupled` | quantum | [gdsfactory quantum-RF PDK](https://github.com/gdsfactory/quantum-rf-pdk) | 1/1 · 1/0 | **4.53 s** · 301 MiB | 1.26 s · 46 MiB | 3.59× · 6.53× | 39 of 40 (`PH.ANGW` differs) |
| `Rings_SymmetricDoubleBus_g=110_large` | photonics | [SiEPIC openEBL 2025-05](https://github.com/SiEPIC/openEBL-2025-05) | 1/0 · 68/0 | **5.12 s** · 309 MiB | 1.17 s · 48 MiB | 4.39× · 6.43× | 37 of 40 (`PH.ANGW`, `PH.SZ3`, `PH.SZ4` differ) |
| `SiN300nmEduKit+TyndallPackaging` (flat OASIS) | photonics | [CORNERSTONE community](https://github.com/cornerstone-uos/cornerstone-community) | 6/0 · 204/0 | **6.25 s** · 337 MiB | 1.64 s · 81 MiB | 3.81× · 4.16× | 39 of 40 (`PH.SZ4` differs) |
| `SiN300nmEduKit+TyndallPackaging` (GDS) | photonics | [CORNERSTONE community](https://github.com/cornerstone-uos/cornerstone-community) | 6/0 · 204/0 | **6.36 s** · 339 MiB | 1.57 s · 83 MiB | 4.05× · 4.09× | 39 of 40 (`PH.SZ4` differs) |
| `daisy_woven` | quantum | [KQCircuits](https://github.com/iqm-finland/KQCircuits) | 33/4 · 11/1 | **10.4 s** · 547 MiB | 1.78 s · 124 MiB | 5.83× · 4.41× | 40 of 40 |
| `EBeam` (the merged shuttle) | photonics | [SiEPIC openEBL 2026-05](https://github.com/SiEPIC/openEBL-2026-05) | 81/0 · 68/0 | **40.6 s** · 560 MiB | 19.3 s · 550 MiB | 2.10× · 1.02× | 38 of 40 (`PH.ANGW`, `PH.SZ4` differ) |
| `SiN300nmEduKit+TyndallPackaging` (GDS) | photonics | [CORNERSTONE community](https://github.com/cornerstone-uos/cornerstone-community) | 203/0 · 6/0 | **52.2 s** · 1012 MiB | 9.01 s · 226 MiB | 5.79× · 4.47× | 37 of 40 (`PH.ANGW`, `PH.SZ3`, `PH.SZ4` differ) |

The counts below give the number of cases where each rule differed. All other rules agreed in every case.

| rule | what it checks | cases | what differs | status |
|---|---|---:|---|---|
| `PH.SZ4` | the primary layer shrunk, then grown, by 0.2 µm | 9 | the same area except slivers along curved and sloped edges, at most 1.91 µm² in a case beyond the 1 dbu allowance; the two tools split that area into different numbers of polygons | known: growing sloped shapes can still differ from KLayout (1.3.1 known issues) |
| `PH.SZ3` | gaps closed by growing, then shrinking, by 0.15 µm, minus the layer | 5 | the same area except slivers along curved and sloped edges, at most 0.025 µm² in a case beyond the 1 dbu allowance; the two tools split that area into different numbers of polygons | the same known item |
| `PH.ANGW` | edges of the primary layer at 20° to 70° | 6 | KLayout selects more edges in 5 cases (1, 1, 8, 362, 936 more). Davinci selects 4 more in 1 case. The area comparison leaves 4 to 362 pieces per case | not yet investigated |
| `PH.OUTS` | polygons of the secondary layer entirely outside the primary | 1 (`flipmon_with_resonator_and_probeline`) | KLayout reports one polygon (41,456 µm²) that Davinci does not | not yet investigated |

<sub>**Source and method.** The photonics deck that ships with Davinci, [`examples/photonics/`](../examples/photonics/): 40 rules (one- and two-layer distance checks, sizing, booleans, relational selections, area and hole filters, edge and corner angles, off-grid vertices, circles), written once for Davinci (`phot_deck.py`) and once for KLayout (`phot.drc`), on the two layers given per case. The 18 cases comprise 6 photonics and 12 superconducting quantum-circuit cases across 16 named designs. The released Davinci 1.3.1 against KLayout 0.30.9 (`klayout -b -r phot.drc`), on the machine above, each pinned to 12 physical cores (`--threads 12`, `-rd threads=12`), one tool at a time, one run per tool per case, KLayout first, with no other benchmark or CI job running (checked during every run); measured 2026-11-21. Peak memory: the whole process tree. The two reports are compared rule by rule: polygon and edge rules by area (XOR) with a 1 dbu allowance, edge-pair rules marker by marker. Not in the CSV.</sub>
<!-- END generated:photdeck -->

## The GPU

The tables above use no GPU: the machine above has none. On one laptop, the whole IHP SG13G2 deck on two designs, CPU only
against CPU + GPU (with `DAVINCI_DEVICE=gpu` the C++ engine sends the work its calibration measured faster on
the GPU to its OpenCL lane; the rest stays on the CPU):

| design (IHP SG13G2, whole deck) | CPU only | CPU + RTX 5070 | CPU only, control | speed-up vs CPU | control vs CPU | peak memory, CPU / CPU + GPU |
|---|---:|---:|---:|---:|---:|---:|
| `psoc-soc__FMD_QNC_final_layout` | 123.9 s (122.3–128.4) | 104.1 s (100.4–105.1) | 121.6 s (120.1–121.6) | **1.19×** | 1.02× | 7.66 / 8.02 GiB |
| `FMD_QNC_ocdcpro_poc` | 93.4 s (92.6–94.8) | 82.0 s (80.9–86.1) | 93.7 s (92.5–94.0) | **1.14×** | 1.00× | 6.04 / 6.11 GiB |

<sub>**Measurement machine:** Intel Core Ultra 9 275HX (24 cores, no SMT) with an NVIDIA GeForce RTX 5070 Laptop GPU (8 GB),
used through OpenCL; each of the 9 runs per design pinned to 12 of its efficiency cores, with other work running on the laptop; 12 GiB
memory cap per run. Davinci 1.3.1's product code (`b9e163bc`; the release's later commits add the version, the docs
and a fix for a check that stopped on development builds, which neither design reaches), IHP SG13G2 deck `835c7f2`, deep mode,
the whole deck with antenna (`--run_mode=deep --thr=12 --table_jobs=12 --max_memory_gb=10 --antenna`). CPU only:
`DAVINCI_DEVICE=cpu`; CPU + GPU: `DAVINCI_DEVICE=gpu`, after one untimed calibration run
(`DAVINCI_OPENCL_RECALIBRATE=1`); a second CPU-only leg as a control. Each configuration ran three times in rotating order. The table gives the median time and range. Peak memory is the largest process-tree peak of the three runs. The reports are
byte-identical across the 9 runs of each design.</sub>

These measurements cover two IHP designs. Other devices have no published whole-deck measurements for this release. [GPU method and limits](guide/hardware.rst)

On one more GPU run of each design, the engine's own counters (`davinci._kernel.lane_counters()`,
`davinci._cppgpu.device_counts()`, read in every process of the run) show what the GPU answered: 4 one-layer
`space` checks and 52 net joins on `psoc-soc__FMD_QNC_final_layout`, 4 `space` checks and 76 net joins on
`FMD_QNC_ocdcpro_poc`; what the GPU could not decide exactly went back to the CPU in the same call, no GPU answer
was rejected and no read-back failed.

<!-- BEGIN generated:scaling -->

## Core scaling

On 8 measured designs (50 GiB budget, alone), 12 to 24 physical cores gave 1.07×–1.73× speed-up, and 12 to 48 CPUs 1.14×–2.04×. `basilisk` and `FMD_QNC_tetrisc_top` peak at 47.9–50.3 GiB from 24 CPUs on, at the 50 GiB budget that sets how many tables are admitted at once, so more CPUs gain less there.

Above 24 CPUs, the extra CPUs are second hardware threads, not additional physical cores. The table worker count also rises up to 24; this measures the runner's combined settings.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/scaling-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="images/scaling-light.svg">
  <img alt="Wall time per design against CPU count, 50 GiB budget, alone; lower is faster." src="images/scaling-light.svg" width="100%">
</picture>

Davinci 1.3.1 on the 24-core Xeon Skylake-class VM with 62 GiB RAM, 12 to 48 CPUs.

| design | fastest measured CPUs | wall s | speed-up, 12 CPUs → fastest | speed-up, 24 → 48 CPUs |
|---|---|---|---|---|
| `basilisk` | 48 | 2653.0 | 1.51× | 1.09× |
| `FMD_QNC_tetrisc_top` | 48 | 2055.9 | 1.33× | 1.25× |
| `FMD_QNC_06_tt_ihp25a_ae4d2f9e` | 48 | 912.3 | 1.68× | 1.19× |
| `fortalesa_chip_final` | 40 | 488.0 | 1.87× | 1.18× |
| `FMD_QNC_greyhound_ihp` | 48 | 545.6 | 1.88× | 1.17× |
| `FMD_QNC_OpenTestChip_R1` | 48 | 147.7 | 1.14× | 1.03× |
| `caravel_180014fb` | 48 | 120.8 | 2.04× | 1.18× |
| `caravel_180056c6` | 48 | 315.1 | 1.65× | 1.05× |

Adding CPUs stopped helping at these measured steps (flat or slower):

- `basilisk`: 36→40 CPUs: 2791.3→2801.6 s.
- `FMD_QNC_tetrisc_top`: 18→24 CPUs: 2548.9→2561.8 s; 30→36 CPUs: 2414.0→2431.6 s.
- `fortalesa_chip_final`: 40→48 CPUs: 488.0→489.0 s.
- `FMD_QNC_OpenTestChip_R1`: 24→30 CPUs: 152.5→154.6 s; 36→40 CPUs: 150.2→154.0 s.
- `caravel_180014fb`: 30→36 CPUs: 137.0→139.7 s.
- `caravel_180056c6`: 24→30 CPUs: 329.9→341.5 s; 36→40 CPUs: 325.1→334.2 s.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="images/scaling-memory-dark.svg">
  <source media="(prefers-color-scheme: light)" srcset="images/scaling-memory-light.svg">
  <img alt="Peak process-tree memory per design against CPU count, in GiB." src="images/scaling-memory-light.svg" width="100%">
</picture>

### Every CPU point and the KLayout comparison

The 12-CPU speed-up baseline is the same design at 50 GiB, alone, from this scaling run. It is not the release run's 12-core measurement, which ran with smaller budgets beside another design (see *Memory budget and sharing at the same 12 CPUs* below).

**Unequal-CPU comparison:** Davinci at N CPUs against KLayout 0.30.9 on 12 physical cores. KLayout was not re-run on more CPUs. Its time is its longest deck part, its peak the largest part's. For finished references, KLayout time / Davinci wall above 1 means Davinci is faster; below 1 means slower. KLayout peak / Davinci peak above 1 means Davinci uses less memory; below 1 means more. Unfinished KLayout time, peak and ratios stay **at least** lower bounds; lower-bound ratios are rounded down. A lower bound below 1 does not establish that Davinci is slower or uses more memory.

#### `basilisk`

On the 24-core Xeon Skylake-class VM with 62 GiB RAM, KLayout 0.30.9 used 12 physical cores. Reference time and process-tree peak: **at least 43200.0 s**, at least 51.00 GiB (did not finish).

| CPUs | wall s | speed-up vs 12 CPUs | peak GiB | CPU-seconds | KLayout time / Davinci wall | KLayout peak / Davinci peak |
|---|---|---|---|---|---|---|
| 12 | 4016.1 | 1.00× | 50.46 | 23113.0 | at least 10.75× | at least 1.01× |
| 18 | 3122.8 | 1.29× | 48.89 | 23377.6 | at least 13.83× | at least 1.04× |
| 24 | 2880.5 | 1.39× | 49.97 | 22706.3 | at least 14.99× | at least 1.02× |
| 30 | 2808.2 | 1.43× | 50.26 | 23327.4 | at least 15.38× | at least 1.01× |
| 36 | 2791.3 | 1.44× | 48.05 | 23375.4 | at least 15.47× | at least 1.06× |
| 40 | 2801.6 | 1.43× | 49.27 | 23909.4 | at least 15.41× | at least 1.03× |
| 48 | 2653.0 | 1.51× | 49.78 | 25153.6 | at least 16.28× | at least 1.02× |

#### `FMD_QNC_tetrisc_top`

On the 24-core Xeon Skylake-class VM with 62 GiB RAM, KLayout 0.30.9 used 12 physical cores. Reference time and process-tree peak: **at least 43200.0 s**, at least 45.87 GiB (did not finish).

| CPUs | wall s | speed-up vs 12 CPUs | peak GiB | CPU-seconds | KLayout time / Davinci wall | KLayout peak / Davinci peak |
|---|---|---|---|---|---|---|
| 12 | 2744.3 | 1.00× | 37.51 | 16558.4 | at least 15.74× | at least 1.22× |
| 18 | 2548.9 | 1.08× | 41.43 | 16854.5 | at least 16.94× | at least 1.10× |
| 24 | 2561.8 | 1.07× | 48.74 | 17011.0 | at least 16.86× | at least 0.94× |
| 30 | 2414.0 | 1.14× | 49.76 | 17227.8 | at least 17.89× | at least 0.92× |
| 36 | 2431.6 | 1.13× | 48.52 | 17430.4 | at least 17.76× | at least 0.94× |
| 40 | 2360.9 | 1.16× | 47.88 | 17515.6 | at least 18.29× | at least 0.95× |
| 48 | 2055.9 | 1.33× | 48.28 | 18835.4 | at least 21.01× | at least 0.95× |

#### `FMD_QNC_06_tt_ihp25a_ae4d2f9e`

On the 24-core Xeon Skylake-class VM with 62 GiB RAM, KLayout 0.30.9 used 12 physical cores. Reference time and process-tree peak: **at least 43200.0 s**, at least 43.11 GiB (did not finish).

| CPUs | wall s | speed-up vs 12 CPUs | peak GiB | CPU-seconds | KLayout time / Davinci wall | KLayout peak / Davinci peak |
|---|---|---|---|---|---|---|
| 12 | 1534.9 | 1.00× | 29.99 | 11338.6 | at least 28.14× | at least 1.43× |
| 18 | 1217.0 | 1.26× | 38.76 | 11135.6 | at least 35.49× | at least 1.11× |
| 24 | 1089.1 | 1.41× | 43.93 | 11215.4 | at least 39.66× | at least 0.98× |
| 30 | 1032.3 | 1.49× | 45.68 | 11758.5 | at least 41.84× | at least 0.94× |
| 36 | 982.1 | 1.56× | 46.47 | 11770.4 | at least 43.98× | at least 0.92× |
| 40 | 951.2 | 1.61× | 44.57 | 12054.4 | at least 45.41× | at least 0.96× |
| 48 | 912.3 | 1.68× | 46.86 | 12980.6 | at least 47.35× | at least 0.91× |

#### `fortalesa_chip_final`

On the 24-core Xeon Skylake-class VM with 62 GiB RAM, KLayout 0.30.9 used 12 physical cores. Reference time and process-tree peak: **5121.1 s**, 44.00 GiB (finished).

| CPUs | wall s | speed-up vs 12 CPUs | peak GiB | CPU-seconds | KLayout time / Davinci wall | KLayout peak / Davinci peak |
|---|---|---|---|---|---|---|
| 12 | 914.2 | 1.00× | 28.51 | 7957.1 | 5.60× | 1.54× |
| 18 | 646.9 | 1.41× | 32.46 | 7663.9 | 7.92× | 1.36× |
| 24 | 575.2 | 1.59× | 39.68 | 7772.3 | 8.90× | 1.11× |
| 30 | 531.3 | 1.72× | 39.43 | 7864.2 | 9.64× | 1.12× |
| 36 | 512.8 | 1.78× | 37.23 | 7937.7 | 9.99× | 1.18× |
| 40 | 488.0 | 1.87× | 38.41 | 8022.6 | 10.49× | 1.15× |
| 48 | 489.0 | 1.87× | 36.79 | 8309.6 | 10.47× | 1.20× |

#### `FMD_QNC_greyhound_ihp`

On the 24-core Xeon Skylake-class VM with 62 GiB RAM, KLayout 0.30.9 used 12 physical cores. Reference time and process-tree peak: **2808.2 s**, 27.75 GiB (finished).

| CPUs | wall s | speed-up vs 12 CPUs | peak GiB | CPU-seconds | KLayout time / Davinci wall | KLayout peak / Davinci peak |
|---|---|---|---|---|---|---|
| 12 | 1023.2 | 1.00× | 25.65 | 9240.6 | 2.74× | 1.08× |
| 18 | 781.0 | 1.31× | 30.59 | 8909.0 | 3.60× | 0.91× |
| 24 | 640.5 | 1.60× | 32.52 | 8787.0 | 4.38× | 0.85× |
| 30 | 613.6 | 1.67× | 32.07 | 8862.9 | 4.58× | 0.87× |
| 36 | 606.8 | 1.69× | 32.36 | 8982.3 | 4.63× | 0.86× |
| 40 | 600.5 | 1.70× | 31.77 | 9092.6 | 4.68× | 0.87× |
| 48 | 545.6 | 1.88× | 30.87 | 9488.7 | 5.15× | 0.90× |

#### `FMD_QNC_OpenTestChip_R1`

On the 24-core Xeon Skylake-class VM with 62 GiB RAM, KLayout 0.30.9 used 12 physical cores. Reference time and process-tree peak: **at least 2498.0 s**, at least 13.74 GiB (did not finish).

| CPUs | wall s | speed-up vs 12 CPUs | peak GiB | CPU-seconds | KLayout time / Davinci wall | KLayout peak / Davinci peak |
|---|---|---|---|---|---|---|
| 12 | 168.6 | 1.00× | 8.05 | 956.3 | at least 14.81× | at least 1.70× |
| 18 | 160.5 | 1.05× | 7.74 | 999.3 | at least 15.56× | at least 1.77× |
| 24 | 152.5 | 1.11× | 9.05 | 1042.9 | at least 16.38× | at least 1.51× |
| 30 | 154.6 | 1.09× | 7.87 | 1135.6 | at least 16.16× | at least 1.74× |
| 36 | 150.2 | 1.12× | 8.04 | 1192.9 | at least 16.62× | at least 1.70× |
| 40 | 154.0 | 1.10× | 8.47 | 1266.6 | at least 16.22× | at least 1.62× |
| 48 | 147.7 | 1.14× | 9.53 | 1328.3 | at least 16.91× | at least 1.44× |

#### `caravel_180014fb`

On the 24-core Xeon Skylake-class VM with 62 GiB RAM, KLayout 0.30.9 used 12 physical cores. Reference time and process-tree peak: **666.2 s**, 11.00 GiB (finished).

| CPUs | wall s | speed-up vs 12 CPUs | peak GiB | CPU-seconds | KLayout time / Davinci wall | KLayout peak / Davinci peak |
|---|---|---|---|---|---|---|
| 12 | 246.1 | 1.00× | 13.55 | 2390.1 | 2.71× | 0.81× |
| 18 | 169.1 | 1.46× | 19.19 | 2325.0 | 3.94× | 0.57× |
| 24 | 142.2 | 1.73× | 20.53 | 2333.8 | 4.69× | 0.54× |
| 30 | 137.0 | 1.80× | 21.50 | 2428.8 | 4.86× | 0.51× |
| 36 | 139.7 | 1.76× | 20.56 | 2444.2 | 4.77× | 0.54× |
| 40 | 136.0 | 1.81× | 20.06 | 2550.3 | 4.90× | 0.55× |
| 48 | 120.8 | 2.04× | 19.71 | 2611.0 | 5.52× | 0.56× |

#### `caravel_180056c6`

On the 24-core Xeon Skylake-class VM with 62 GiB RAM, KLayout 0.30.9 used 12 physical cores. Reference time and process-tree peak: **995.9 s**, 17.73 GiB (finished).

| CPUs | wall s | speed-up vs 12 CPUs | peak GiB | CPU-seconds | KLayout time / Davinci wall | KLayout peak / Davinci peak |
|---|---|---|---|---|---|---|
| 12 | 519.8 | 1.00× | 27.53 | 5210.5 | 1.92× | 0.64× |
| 18 | 367.4 | 1.41× | 30.34 | 5146.7 | 2.71× | 0.58× |
| 24 | 329.9 | 1.58× | 36.99 | 5124.7 | 3.02× | 0.48× |
| 30 | 341.5 | 1.52× | 39.09 | 5214.9 | 2.92× | 0.45× |
| 36 | 325.1 | 1.60× | 37.51 | 5317.5 | 3.06× | 0.47× |
| 40 | 334.2 | 1.56× | 38.04 | 5406.2 | 2.98× | 0.47× |
| 48 | 315.1 | 1.65× | 38.96 | 5556.1 | 3.16× | 0.46× |

### Memory budget and sharing at the same 12 CPUs

Release: two designs at a time, 12 table workers, budgets of 30 GiB for IHP and 10 GiB for GF180. Scaling: alone, 12 table workers, 50 GiB. Both the budget and sharing changed; these rows do not isolate either cause. A planning budget is not a hard peak-memory cap.

Davinci 1.3.1 on 12 physical cores of the 24-core Xeon Skylake-class VM with 62 GiB RAM. Peaks cover the whole process tree.

| design | release budget GiB | release wall s | release peak GiB | 50 GiB alone wall s | 50 GiB alone peak GiB | release / alone wall | alone / release peak |
|---|---|---|---|---|---|---|---|
| `basilisk` | 30 | 5033.1 | 32.78 | 4016.1 | 50.46 | 1.25× | 1.54× |
| `FMD_QNC_tetrisc_top` | 30 | 4062.3 | 30.61 | 2744.3 | 37.51 | 1.48× | 1.23× |
| `FMD_QNC_06_tt_ihp25a_ae4d2f9e` | 30 | 1789.4 | 30.40 | 1534.9 | 29.99 | 1.17× | 0.99× |
| `fortalesa_chip_final` | 30 | 979.2 | 22.26 | 914.2 | 28.51 | 1.07× | 1.28× |
| `FMD_QNC_greyhound_ihp` | 30 | 1163.8 | 20.35 | 1023.2 | 25.65 | 1.14× | 1.26× |
| `FMD_QNC_OpenTestChip_R1` | 30 | 178.1 | 8.21 | 168.6 | 8.05 | 1.06× | 0.98× |
| `caravel_180014fb` | 10 | 321.4 | 7.99 | 246.1 | 13.55 | 1.31× | 1.70× |
| `caravel_180056c6` | 10 | 1172.2 | 9.55 | 519.8 | 27.53 | 2.26× | 2.88× |

`caravel_180056c6`: the release run took 1172.2 s at 9.55 GiB peak; KLayout took 995.9 s at 17.73 GiB peak (0.85× KLayout time / Davinci wall, so Davinci was slower). At the same 12 CPUs with 50 GiB alone, Davinci took 519.8 s (2.26× release / alone wall) at 27.53 GiB peak (2.88× alone / release peak); KLayout time / Davinci wall became 1.92×, and KLayout peak / Davinci peak 0.64× (Davinci uses more memory).

A release / alone wall ratio above 1 means the alone run is faster; an alone / release peak ratio above 1 means it uses more memory. The table shows the time–memory trade without a general recommendation.

### Scaling method

**Method.** Davinci 1.3.1, measured on engine `b9e163bc`, IHP SG13G2 deck `835c7f2`, GF180MCU deck `89e97ce`; the release's later changes do not affect these designs, as above. The machine above: 24 physical cores / 48 hardware threads, 3 sockets, 62 GiB, no swap. At 12, 18 and 24 CPUs, one hardware thread per physical core; at 30, 36, 40 and 48, all 24 cores plus the second thread of the first N−24 cores. CPU IDs are the first N even IDs through 46 up to 24 CPUs, then all even IDs plus the first N−24 odd IDs. One design at a time, with no other benchmark or CI job running (checked during every run). Whole deck, deep mode, with antenna: `--thr=N --max_memory_gb=50`; IHP `--table_jobs=min(N,24)`, GF180 `--mp=min(N,24) --variant=C --offgrid --density`. Peak memory covers the whole process tree; CPU-seconds measure CPU work, not wall time. One run per point: small differences between neighbouring CPU counts are within run-to-run noise; measured minima do not establish an optimum. Reports are byte-identical across the measured CPU counts of each design (md5 checked). Reports match the supplied release hashes.

<!-- END generated:scaling -->

## Not measured for 1.3.1

- Whole-deck GPU runs on GF180MCU, photonics and IHP designs beyond the two measured above.

## The designs, as CSV

**[results/davinci-1.3.1-vs-klayout-0.30.9.csv](results/davinci-1.3.1-vs-klayout-0.30.9.csv)**: per design and CPU
count (12 cores; the four largest IHP SG13G2 designs also 48 CPUs), KLayout 0.30.9's longest part and largest part's peak, Davinci 1.3.1's wall time and peak, the two ratios and
whether they are measured or lower bounds, whether the design is in the averages, and the report comparison.

The 1.3.0 release's comparison stays beside it:
[results/davinci-1.3.0-vs-klayout-0.30.9.csv](results/davinci-1.3.0-vs-klayout-0.30.9.csv).
