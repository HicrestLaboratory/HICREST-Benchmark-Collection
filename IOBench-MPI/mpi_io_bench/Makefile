# Build mpi_io_bench. Needs mpicc, nc-config and PNETCDF_DIR from the software stack, and
# ZARRS_DIR pointing to a zarrs_ffi checkout built with:
#   cargo build --release --features cbindgen --features zarrs/zstd
CC = mpicc
CFLAGS ?= -O2 -g
ZARRS_FFI_VERSION := $(shell sed -n 's/^version = "\(.*\)"/\1/p' $(ZARRS_DIR)/Cargo.toml | head -1)
override CFLAGS += -std=gnu11 -Wall -Wextra $(shell nc-config --cflags) -I$(PNETCDF_DIR)/include -I$(ZARRS_DIR) \
                   -DZARRS_FFI_VERSION='"$(ZARRS_FFI_VERSION)"'
LDLIBS = $(shell nc-config --libs) -L$(PNETCDF_DIR)/lib -lpnetcdf \
         -L$(ZARRS_DIR)/target/release -lzarrs_ffi -Wl,-rpath,$(ZARRS_DIR)/target/release -lm

BUILD = ../build
SOURCES = main.c gen.c backend_netcdf4.c backend_pnetcdf.c backend_zarr.c
OBJECTS = $(SOURCES:%.c=$(BUILD)/%.o)

$(BUILD)/mpi_io_bench: $(OBJECTS)
	$(CC) -o $@ $^ $(LDLIBS)

$(BUILD)/%.o: %.c bench.h Makefile | $(BUILD)
	$(CC) $(CFLAGS) -c -o $@ $<

$(BUILD):
	mkdir -p $@

clean:
	rm -rf $(BUILD)

.PHONY: clean
