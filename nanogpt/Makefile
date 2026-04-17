CC      = gcc
CFLAGS  = -O2 -Wall -Wextra -std=c11 -g -D_POSIX_C_SOURCE=199309L
LDFLAGS = -lm

SRCS = main.c tensor.c allocator.c quantize.c attention.c
OBJS = $(SRCS:.c=.o)
BIN  = nano

.PHONY: all clean run

all: $(BIN)

$(BIN): $(OBJS)
	$(CC) $(CFLAGS) -o $@ $^ $(LDFLAGS)

%.o: %.c
	$(CC) $(CFLAGS) -c -o $@ $<

run: $(BIN)
	./$(BIN)

clean:
	rm -f $(OBJS) $(BIN)
