# MoE Expert Router & VRAM Balancer — Makefile
# Compila il componente C++ di monitoraggio GPU

CXX      := g++
CXXFLAGS := -std=c++17 -O2 -Wall -Wextra -pthread -Iinclude
LDFLAGS  := -l:libnvidia-ml.so.1

SRCDIR   := src
BUILDDIR := build
TARGET   := $(BUILDDIR)/moe_router

SOURCES  := $(SRCDIR)/gpu_monitor.cpp \
            $(SRCDIR)/expert_router.cpp \
            $(SRCDIR)/main.cpp

OBJECTS  := $(patsubst $(SRCDIR)/%.cpp,$(BUILDDIR)/%.o,$(SOURCES))

.PHONY: all clean test run

all: $(TARGET)

$(BUILDDIR):
	mkdir -p $(BUILDDIR)

$(BUILDDIR)/%.o: $(SRCDIR)/%.cpp | $(BUILDDIR)
	$(CXX) $(CXXFLAGS) -I$(SRCDIR) -c $< -o $@

$(TARGET): $(OBJECTS)
	$(CXX) $(CXXFLAGS) $(OBJECTS) -o $(TARGET) $(LDFLAGS)

run: $(TARGET)
	./$(TARGET)

test: $(TARGET)
	@echo "=== Test unitari ==="
	@./$(TARGET) --test

clean:
	rm -rf $(BUILDDIR)
