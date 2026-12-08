# Local workflow. Everything here also runs in the Docker build environment.
#
#   make test         # default Rust suite
#   make check        # fmt + clippy + tests + JS syntax check
#   make eval         # native train + test accuracy using CONFIG
#   make wasm         # build the engine for wasm32-unknown-unknown into pkg/
#   make serve        # serve the browser app at :8000
#   make play         # same, via docker compose
#   make build-env    # run the fast CI gate inside the build container
#   make clean        # remove build artifacts

CARGO   ?= cargo
PORT    ?= 8000
CONFIG  ?= config/default.toml
COMPOSE ?= docker compose -f docker/compose.yaml

.PHONY: all check fmt clippy test js eval wasm serve play stop build-env clean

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
