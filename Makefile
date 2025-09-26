CXX      = g++
CXXFLAGS = -std=c++17 -pthread -Iinclude -O3
LDFLAGS  = -lm

SRC    = src/yolov2.cpp
OBJ    = $(SRC:.cpp=.o)
TARGET = yolov2

all:
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $(TARGET) $(SRC)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $<

clean:
	rm -f $(OBJ) $(TARGET)
