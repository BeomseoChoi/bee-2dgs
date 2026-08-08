HOST_UID := $(shell id -u)
HOST_GID := $(shell id -g)
COMPOSE = HOST_UID=$(HOST_UID) HOST_GID=$(HOST_GID) docker compose -f .docker/docker-compose.yml

.PHONY: up down shell rebuild logs ps clean build prepare train test view

up:
	@$(COMPOSE) up -d --build

down:
	@$(COMPOSE) down

shell:
	@$(COMPOSE) exec research bash

rebuild:
	@$(COMPOSE) up -d --build --force-recreate

logs:
	@$(COMPOSE) logs -f research

ps:
	@$(COMPOSE) ps

clean:
	@$(COMPOSE) down -v

build:
	@./scripts/build.sh

prepare:
	@if [ -z "$(DATASET)" ]; then echo "Usage: make prepare DATASET=scan24"; exit 2; fi
	@./scripts/prepare_dataset.sh "$(DATASET)"

train:
	@if [ -z "$(DATASET)" ]; then echo "Usage: make train DATASET=scan24"; exit 2; fi
	@./scripts/train.sh "$(DATASET)"

test:
	@if [ -z "$(CHECKPOINT)" ]; then echo "Usage: make test CHECKPOINT=outputs/.../checkpoint_XXXXXX.pt"; exit 2; fi
	@./scripts/test.sh "$(CHECKPOINT)"

view:
	@if [ -z "$(CHECKPOINT)" ]; then echo "Usage: make view CHECKPOINT=outputs/.../checkpoint_XXXXXX.pt"; exit 2; fi
	@./scripts/view.sh "$(CHECKPOINT)"
