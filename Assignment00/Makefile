CXX := clang++
CXXFLAGS := -std=c++17 -O3 -Wall -Wextra
ifeq ($(shell uname -s),Darwin)
OMP_PREFIX := $(shell brew --prefix libomp)
OMP_FLAGS := -Xpreprocessor -fopenmp -I$(OMP_PREFIX)/include
OMP_LIBS := -L$(OMP_PREFIX)/lib -Wl,-rpath,$(OMP_PREFIX)/lib -lomp
else
CXX := g++
OMP_FLAGS := -fopenmp
OMP_LIBS := -fopenmp
endif
.PHONY: all run clean
all: lab0
lab0: main.cpp
	$(CXX) $(CXXFLAGS) $(OMP_FLAGS) $< $(OMP_LIBS) -o $@
run: lab0
	python3 run.py
clean:
	rm -f lab0
