.PHONY: install data run report firmware test lint all

install:
	pip install -e ".[dev]"

data:
	vibfault data --dest data/cwru

run:
	vibfault run --data data/cwru

firmware:
	$(MAKE) -C firmware/stm32f4
	arm-none-eabi-size firmware/stm32f4/build/vibfault.elf > results/firmware_size.txt

report:
	vibfault report

all: data run firmware report

test:
	pytest -q

lint:
	ruff check . && ruff format --check .
