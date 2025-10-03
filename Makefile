CXX      = g++
CXXFLAGS = -std=c++17 -pthread -Iinclude -O3
LDFLAGS  = -lm

SRC    = src/yolov2.cpp
TARGET = yolov2

PROFILE_SRC    = src/yolov2_profile.cpp
PROFILE_TARGET = yolov2_profile

all: $(TARGET)

$(TARGET):
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $(TARGET) $(SRC)

$(PROFILE_TARGET):
	$(CXX) $(CXXFLAGS) $(LDFLAGS) -o $(PROFILE_TARGET) $(PROFILE_SRC)

%.o: %.cpp
	$(CXX) $(CXXFLAGS) -c $<

clean:
	rm -f $(TARGET) $(PROFILE_TARGET)
