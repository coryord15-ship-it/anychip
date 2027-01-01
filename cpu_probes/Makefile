# Build CPU probes. Linux gcc/clang. Smoke binaries are the CI path.
CC ?= cc
CFLAGS ?= -O2 -std=c11 -Wall
AVX2 ?= -mavx2 -mfma
# AVX-512 bodies use target attributes so the binary still starts on
# hosts without AVX-512. Do not pass -mavx512f globally.

PROBES = insn_lat cache_lat membw c2c_lat avx512_cost boost_wake mitigation_cost

.PHONY: all clean smoke

all: $(PROBES)

insn_lat: insn_lat.c common.h
	$(CC) $(CFLAGS) $(AVX2) -o $@ insn_lat.c

avx512_cost: avx512_cost.c common.h
	$(CC) $(CFLAGS) $(AVX2) -o $@ avx512_cost.c

boost_wake: boost_wake.c common.h
	$(CC) $(CFLAGS) $(AVX2) -o $@ boost_wake.c

cache_lat: cache_lat.c common.h
	$(CC) $(CFLAGS) -o $@ cache_lat.c

membw: membw.c common.h
	$(CC) $(CFLAGS) -o $@ membw.c

c2c_lat: c2c_lat.c common.h
	$(CC) $(CFLAGS) -pthread -o $@ c2c_lat.c

mitigation_cost: mitigation_cost.c common.h
	$(CC) $(CFLAGS) -o $@ mitigation_cost.c

smoke: all
	./insn_lat --smoke --cpu 0
	./cache_lat --smoke --cpu 0 --bytes 32768
	./membw --smoke --cpu 0
	./c2c_lat --smoke --cpu-a 0 --cpu-b 1
	./avx512_cost --smoke --cpu 0
	./boost_wake --smoke --cpu 0
	./mitigation_cost --smoke --cpu 0

clean:
	rm -f $(PROBES)
