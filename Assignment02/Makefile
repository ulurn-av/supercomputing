MPICXX ?= mpicxx
CXXFLAGS ?= -O3 -std=c++11 -fopenmp
TARGET = poisson

all: $(TARGET)

$(TARGET): main.cpp
	$(MPICXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f $(TARGET)

.PHONY: all clean
