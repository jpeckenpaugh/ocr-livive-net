# Local workflow. Everything here also runs in the Docker build environment.
#
#   make test           # default Rust suite
#   make check          # fmt + clippy + tests + JS syntax check
#   make eval           # native train + test accuracy using CONFIG
#   make eval-artifacts # write ONNX parity artifacts into EVAL_DIR
#   make verify-onnx    # check EVAL_DIR ONNX models and Rust parity (needs uv)
#   make eval-onnx      # eval-artifacts + verify-onnx
#   make baseline       # refresh data/baseline.json for all plotted sizes
#   make wasm           # build the engine for wasm32-unknown-unknown into pkg/
#   make serve          # serve the browser app at :8000
#   make play           # same, via docker compose
#   make build-env      # run the fast CI gate inside the build container
#   make clean          # remove build artifacts

CARGO   ?= cargo
PORT    ?= 8000
CONFIG  ?= config/default.toml
COMPOSE ?= docker compose -f docker/compose.yaml
EVAL_DIR ?= target/eval
# Python dev/CI tools for ONNX parity (scripts/requirements-onnx.txt); not Rust crates.
ONNX_PYTHON ?= uv run --quiet --python 3.12 --with onnx==1.23.2 --with onnxruntime==1.32.0 --with numpy==2.5.5 python

.PHONY: all check fmt clippy test js eval eval-artifacts verify-onnx eval-onnx baseline wasm serve play stop build-env clean

all: check

check: fmt clippy test js

fmt:
	$(CARGO) fmt --all -- --check

clippy:
	$(CARGO) clippy --all-targets -- -D warnings

test:
	$(CARGO) test --all-targets

js:
	node --check web/app.js
	node --check web/worker.js

eval:
	$(CARGO) run --release --example eval -- --config $(CONFIG)

eval-artifacts:
	$(CARGO) run --release --example eval -- --config $(CONFIG) --emit-dir $(EVAL_DIR)

verify-onnx:
	$(ONNX_PYTHON) scripts/verify_onnx.py $(EVAL_DIR)

eval-onnx: eval-artifacts
	$(ONNX_PYTHON) scripts/verify_onnx.py $(EVAL_DIR)

baseline:
	$(CARGO) run --release --example eval -- --config $(CONFIG) --write-baseline data/baseline.json

wasm:
	./scripts/build-web.sh

serve:
	./scripts/serve.sh $(PORT)

play:
	$(COMPOSE) up --build -d play
	@echo "playing at http://localhost:8000 (stop with 'make stop')"

stop:
	$(COMPOSE) down

build-env:
	$(COMPOSE) run --rm build

clean:
	$(CARGO) clean
