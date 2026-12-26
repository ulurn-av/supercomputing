CXX = mpicxx
CXXFLAGS = -std=c++17 -O2 -Wall -Wextra -pthread
TARGET = lab4

.PHONY: all clean benchmark

all: $(TARGET)

$(TARGET): main.cpp
	$(CXX) $(CXXFLAGS) main.cpp -o $(TARGET)

benchmark: $(TARGET)
	./benchmark.sh
	./benchmark_baseline.sh

clean:
	rm -f $(TARGET)
