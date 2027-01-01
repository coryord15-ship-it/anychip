# AnyChip Capability Matrix — measured, all 260 cells

Every cell below was MEASURED on the device named — native, shimmed, or emulated —
or is marked absent only after a failed attempt. Unmeasured is never guessed.
Source: `chips/<vendor>/<chip-id>/profile.json` in this repo (the same files the tools read and write).
Devices: gfx1201 = RX 9070 XT, gfx1010 = RX 5700 XT, gfx1036 = Ryzen iGPU,
cpu = Ryzen 9 9900X3D, cpu+igpu9900 = the combined CPU+iGPU device.

> **Correction, Dec 17, 2026:** the Dec 12 CPU column understated the 9900X3D by
> about 31-50x because we set the wrong threading variable (the system BLAS is
> BLIS, not OpenBLAS). The CPU column below is the re-measured one; GPU rows
> were never affected. See `CORRECTION-CPU-ROW.md`.

| type | gfx1201 | gfx1010 | gfx1036 | cpu | cpu+igpu9900 |
|---|---|---|---|---|---|
| fp64 | native (0.634) | native (0.595) | native (0.03346830835513671) | native (0.8630053120506092) | emulated (0.06345115628976972) |
| fp32 | native (11.48) | native (5.344) | shimmed (0.5172032514494912) | native (1.948495383610839) | emulated (0.7850429976590161) |
| tf32 | emulated (12.518) | emulated (5.563) | emulated (0.5164385857989586) | emulated (1.9577143228343874) | emulated (0.776971562669846) |
| fp16 | native (35.99) | native (2.866) | shimmed (0.9882935611958588) | shimmed (0.0008185183524682837) | emulated (1.1129873578878284) |
| bf16 | native (36.51) | shimmed (2.696) | shimmed (0.2975828457695316) | emulated (1.9230650783872876) | emulated (1.0753676788937476) |
| fp8_e4m3 | native (82.64) | emulated (2.857) | emulated (0.9890293065758762) | emulated (1.8879287284566546) | emulated (1.2606953854249654) |
| fp8_e5m2 | native (83.17) | emulated (2.854) | emulated (0.9892115970995347) | emulated (1.9333271835222234) | emulated (1.3384156524082846) |
| fp4_e2m1 | emulated (36.69) | emulated (2.874) | emulated (0.9891989354198774) | emulated (1.98271060673541) | emulated (1.1569578622508454) |
| int4 | emulated (36.295) | emulated (5.18) | emulated (0.9889665369744911) | emulated (1.944065722773813) | emulated (1.1219482959909055) |
| int8 | native (76.47) | native (4.532) | emulated (0.9889029044246679) | emulated (1.8873356600600166) | emulated (1.154417652431618) |
| uint8 | emulated (35.846) | emulated (2.848) | emulated (0.9892045172342806) | emulated (1.9303631562419659) | emulated (1.226797195015659) |
| int16 | emulated (11.423) | emulated (5.465) | emulated (0.5164693913674633) | emulated (1.9259550065273285) | emulated (0.777144520555566) |
| int32 | emulated (0.633) | emulated (0.595) | emulated (0.03351889308292286) | emulated (0.8359394202690307) | emulated (0.06501025832827334) |
| uint32 | emulated (35.765) | emulated (2.837) | emulated (0.9889254918967031) | emulated (1.9626716189029152) | emulated (1.0417702214889197) |
| int64 | emulated (0.633) | emulated (0.595) | emulated (0.033522222892375324) | emulated (0.8384746021279974) | emulated (0.06501823515791483) |
| complex_fp16 | emulated (8.578) | emulated (4.039) | emulated (0.5053963416604332) | emulated (2.0180090097721393) | emulated (0.805467727454494) |
| complex_fp32 | native (8.59) | native (4.013) | emulated (0.5054913263136402) | native (1.997289737962475) | emulated (0.7947296846983465) |
| complex_fp64 | native (0.636) | native (0.621) | emulated (0.03345799955297217) | native (0.8553793531494556) | emulated (0.06608476164640628) |
| fp80_x87 | emulated (0.634) | emulated (0.597) | emulated (0.033510790622503006) | emulated (0.8496151942827121) | emulated (0.06509901531058042) |
| fp128 | emulated (0.634) | emulated (0.596) | emulated (0.03351563520407055) | emulated (0.8391163451513253) | emulated (0.0651210127798606) |
| decimal32 | emulated (0.633) | emulated (0.595) | emulated (0.03352039914461481) | emulated (0.857629099828793) | emulated (0.06508349191750819) |
| decimal64 | emulated (0.632) | emulated (0.596) | emulated (0.03352037197624528) | emulated (0.8331365660299683) | emulated (0.06524772192272309) |
| decimal128 | emulated (0.634) | emulated (0.596) | emulated (0.03351567971790408) | emulated (0.8612828353539173) | emulated (0.06524554118466695) |
| avx512_fp16_vector | emulated (11.515) | emulated (5.563) | emulated (0.5165216040048854) | emulated (1.9742950325652149) | emulated (0.7871503637954381) |
| cpu_bf16_dot_vector | emulated (11.505) | emulated (5.579) | emulated (0.5167640103008716) | emulated (1.9019108244985945) | emulated (1.1532006264576942) |
| cpu_int8_vnni_vector | emulated (76.16) | emulated (4.595) | emulated (0.5164897611912993) | emulated (1.9125100356540363) | emulated (1.1211761598577508) |
| amx_tile_int8 | emulated (76.003) | emulated (4.691) | emulated (0.5165137679099094) | emulated (1.923964219548155) | emulated (1.1613512600561353) |
| amx_tile_bf16 | emulated (11.492) | emulated (5.58) | emulated (0.5167467883664649) | emulated (1.9790893663453153) | emulated (1.1030108372690226) |
| fp8_e4m3_fnuz | emulated (35.973) | emulated (2.844) | emulated (0.9890000301376664) | emulated (1.946934213371673) | emulated (0.9553851841245349) |
| fp8_e5m2_fnuz | emulated (35.994) | emulated (2.816) | emulated (0.9890928472547061) | emulated (1.895060206705434) | emulated (1.0090151720173246) |
| fp6_e3m2 | emulated (36.626) | emulated (2.859) | emulated (0.9891215937621773) | emulated (1.9805973980673446) | emulated (1.0700625472697254) |
| fp6_e2m3 | emulated (36.694) | emulated (2.839) | emulated (0.989052412304374) | emulated (1.969692212431407) | emulated (1.3462997447707987) |
| mxfp8 | emulated (35.782) | emulated (2.875) | emulated (0.9890860139536346) | emulated (1.9096305679733614) | emulated (1.1241585062226305) |
| mxfp6 | emulated (35.983) | emulated (2.864) | emulated (0.9890949484828989) | emulated (1.9401313797856543) | emulated (1.2578116286863594) |
| mxfp4 | emulated (36.096) | emulated (2.863) | emulated (0.988744302633039) | emulated (1.8992029797889216) | emulated (1.143750239990203) |
| mxint8 | emulated (35.719) | emulated (2.862) | emulated (0.9889732889273251) | emulated (1.9503755279379156) | emulated (1.1366852736502553) |
| nvfp4 | emulated (35.787) | emulated (2.858) | emulated (0.9889697535041483) | emulated (1.9385890462693682) | emulated (1.2316638371111275) |
| uint16 | emulated (35.822) | emulated (2.811) | emulated (0.9890213866973226) | emulated (1.9607640119005207) | emulated (1.206799205392226) |
| uint64 | emulated (35.974) | emulated (2.813) | emulated (0.9890677409325702) | emulated (1.9288310038513101) | emulated (1.3032574807708064) |
| neon_int8_vector | emulated (76.246) | emulated (4.614) | emulated (0.516695538460555) | emulated (1.9031035091504889) | emulated (1.146230210571942) |
| neon_fp16_vector | emulated (11.63) | emulated (5.554) | emulated (0.5165092428066849) | emulated (1.9663487620762736) | emulated (0.8418908671325124) |
| neon_fp32_vector | emulated (11.485) | emulated (5.521) | emulated (0.51666064117927) | emulated (1.9592647939068906) | emulated (0.7923375297091678) |
| neon_fp64_vector | emulated (0.634) | emulated (0.595) | emulated (0.033512159473997286) | emulated (0.835308982849493) | emulated (0.06431352608054158) |
| fp16_arm_alt | emulated (11.618) | emulated (5.566) | emulated (0.516488200654004) | emulated (1.981616409754747) | emulated (0.8187134336760229) |
| arm_int8_dot_vector | emulated (75.918) | emulated (4.614) | emulated (0.5166696968166659) | emulated (1.939182044912443) | emulated (1.2741716055299737) |
| arm_bf16_dot_vector | emulated (11.476) | emulated (5.587) | emulated (0.516801256600682) | emulated (1.902907470182906) | emulated (1.102683757571211) |
| sve_fp32_vector | emulated (11.383) | emulated (5.528) | emulated (0.5166459894179578) | emulated (1.9213069173234838) | emulated (0.8086740976985348) |
| sve_fp64_vector | emulated (0.634) | emulated (0.596) | emulated (0.03352219985490309) | emulated (0.8493606477723886) | emulated (0.06490880147213794) |
| sme_za_tile_fp32 | emulated (11.448) | emulated (5.532) | emulated (0.5165117879754136) | emulated (1.9452234473176382) | emulated (0.8342429920903645) |
| mve_int8_vector | emulated (75.915) | emulated (4.664) | emulated (0.5167083763173268) | emulated (1.9048865796586572) | emulated (1.1233872923085346) |
| mve_fp16_vector | emulated (11.566) | emulated (5.561) | emulated (0.5166568220148602) | emulated (1.965752642368498) | emulated (0.8438673479743348) |
| mve_fp32_vector | emulated (11.599) | emulated (5.524) | emulated (0.5166654455354894) | emulated (1.9181845822575516) | emulated (0.7987618623684419) |

Numbers in parentheses are the measured throughput recorded in the profile cell
(TFLOPS/TOPS as recorded per type; see each profile's `evidence` field for the run
behind every cell). Campaign: Dec 11–12, 2026 — 260 of 260 cells measured,
zero unknown, zero absent-by-argument.
