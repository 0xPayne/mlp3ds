# Builds mlp3ds.3dsx with devkitARM. Run tools/fetch_mnist.sh first so the
# app can teach and train: MNIST goes into the app's romfs.
ifeq ($(strip $(DEVKITARM)),)
$(error Set DEVKITARM, for example export DEVKITARM=/opt/devkitpro/devkitARM)
endif
include $(DEVKITARM)/3ds_rules

TARGET  := mlp3ds
CTRU    := $(DEVKITPRO)/libctru
SOURCES := main.c ../tools/digits.c $(wildcard ../src/*.c)
HEADERS := ../include/mlp3ds.h ../src/mlp_internal.h ../tools/digits.h
MNIST   := train-images-idx3-ubyte train-labels-idx1-ubyte \
           t10k-images-idx3-ubyte t10k-labels-idx1-ubyte

ARCH    := -march=armv6k -mtune=mpcore -mfloat-abi=hard -mtp=soft
CFLAGS  := -std=gnu99 -O2 -Wall -Wextra -mword-relocations -ffunction-sections \
           $(ARCH) -D__3DS__ -I../include -I../tools -I$(CTRU)/include
LDFLAGS := -specs=3dsx.specs $(ARCH) -L$(CTRU)/lib
LIBS    := -lcitro2d -lcitro3d -lctru -lm

.PHONY: all clean

all: $(TARGET).3dsx

$(TARGET).elf: $(SOURCES) $(HEADERS)
	$(CC) $(CFLAGS) $(SOURCES) $(LDFLAGS) $(LIBS) -o $@

$(TARGET).smdh:
	smdhtool --create "mlp3ds" "Draw a digit, teach it your handwriting" \
		"mlp3ds" $(CTRU)/default_icon.png $@

romfs/%-ubyte: ../data/%-ubyte
	cp $< $@

$(TARGET).3dsx: $(TARGET).elf $(TARGET).smdh romfs/digits.mlp3 $(addprefix romfs/,$(MNIST))
	3dsxtool $< $@ --smdh=$(TARGET).smdh --romfs=romfs

clean:
	rm -f $(TARGET).elf $(TARGET).smdh $(TARGET).3dsx $(addprefix romfs/,$(MNIST))
