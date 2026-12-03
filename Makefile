# One-line entry points. Every target expands to a single python command, so
# they are also documentation: if `make` is not available, copy the line.
#
#   make train      DATA_DIR=D:/ai-data/cifar10
#   make gtsrb      DATA_DIR=D:/ai-data/gtsrb
#   make analyze
#
# Override the defaults on the command line; nothing here is machine-specific.

PYTHON   ?= python
DATA_DIR ?= data
EPOCHS   ?= 20

.PHONY: help install train evaluate analyze selective gtsrb gtsrb-eval

help:
	@echo "make install    install pinned dependencies"
	@echo "make train      train on CIFAR-10            (DATA_DIR, EPOCHS)"
	@echo "make evaluate   evaluate the CIFAR-10 checkpoint"
	@echo "make analyze    robustness + efficiency + error analysis"
	@echo "make gtsrb      train on GTSRB              (DATA_DIR)"
	@echo "make gtsrb-eval evaluate the GTSRB checkpoint"
	@echo ""
	@echo "example: make train DATA_DIR=D:/ai-data/cifar10"

install:
	$(PYTHON) -m pip install -r requirements.txt

train:
	$(PYTHON) main.py --mode train --data-dir $(DATA_DIR) --epochs $(EPOCHS)

evaluate:
	$(PYTHON) main.py --mode evaluate --data-dir $(DATA_DIR)

analyze:
	$(PYTHON) analyze.py --mode all --data-dir $(DATA_DIR)

selective:
	$(PYTHON) selective.py --dataset cifar10 --data-dir $(DATA_DIR)

predict:
	$(PYTHON) predict.py $(IMAGE) --dataset cifar10

active:
	$(PYTHON) active_learning.py --dataset cifar10 --data-dir $(DATA_DIR)

gtsrb:
	$(PYTHON) main.py --mode train --dataset gtsrb --data-dir $(DATA_DIR) --epochs 15 --output-dir outputs-gtsrb

gtsrb-eval:
	$(PYTHON) main.py --mode evaluate --dataset gtsrb --data-dir $(DATA_DIR) --checkpoint outputs-gtsrb/best.pt --output-dir outputs-gtsrb
