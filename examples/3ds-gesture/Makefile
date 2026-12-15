# Builds mlp3ds-gesture.3dsx. Needs devkitPro with 3ds-dev, which brings
# citro2d for the drawing.
ifeq ($(strip $(DEVKITARM)),)
$(error Set DEVKITARM, for example export DEVKITARM=/opt/devkitpro/devkitARM)
endif

include $(DEVKITARM)/3ds_rules

TARGET  := mlp3ds-gesture
CTRU    := $(DEVKITPRO)/libctru
SOURCES := main.c gesture.c ui.c $(wildcard ../../src/*.c)
HEADERS := gesture.h ui.h ../../include/mlp3ds.h ../../src/mlp_internal.h

ARCH    := -march=armv6k -mtune=mpcore -mfloat-abi=hard -mtp=soft
CFLAGS  := -std=gnu99 -O2 -Wall -Wextra -mword-relocations -ffunction-sections \
           $(ARCH) -D__3DS__ -I../../include -I$(CTRU)/include
LDFLAGS := -specs=3dsx.specs $(ARCH) -L$(CTRU)/lib
LIBS    := -lcitro2d -lcitro3d -lctru -lm

.PHONY: all clean

all: $(TARGET).3dsx

$(TARGET).elf: $(SOURCES) $(HEADERS)
	$(CC) $(CFLAGS) $(SOURCES) $(LDFLAGS) $(LIBS) -o $@

$(TARGET).smdh:
	smdhtool --create "mlp3ds gestures" "Teach it gestures with the gyroscope" \
		"mlp3ds" $(CTRU)/default_icon.png $@

$(TARGET).3dsx: $(TARGET).elf $(TARGET).smdh
	3dsxtool $< $@ --smdh=$(TARGET).smdh

clean:
	rm -f $(TARGET).elf $(TARGET).smdh $(TARGET).3dsx
