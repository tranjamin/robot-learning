# Tournament 1 (Vienna 4-Duck Racing): run everything inside Docker, on the CPU.

GPU ?= 0
IMAGE ?= $(if $(filter 1,$(GPU)),tournament1:gpu,tournament1:cpu)
GPU_FLAGS := $(if $(filter 1,$(GPU)),--gpus all,)
HIGH ?= high.onnx
LOW_DEFAULT := $(if $(wildcard 1_Tournament/low.onnx),low.onnx,checkpoints/base_walker.onnx)
LOW ?=
POLICY ?= $(HIGH)
ENVS ?= 8
LOW_EXAMPLE_STEPS ?= 500000
HIGH_EXAMPLE_STEPS ?= 120000
SUB ?= submission
SCRIMMAGE ?= scrimmage
SCRIPT ?=
ARGS ?=
SEEDS ?= 15 17 18
WORKERS ?= 4
HEAT ?= 1
VIDEO ?=
VIEW ?= 1
PORT ?= 8080

UID_GID := $(shell id -u):$(shell id -g)
DOCKER := docker run --rm -e HOME=/tmp -e PYTHONPATH=/workspace/1_Tournament -e PYTHONUNBUFFERED=1 -u $(UID_GID) $(GPU_FLAGS) -v "$(CURDIR):/workspace" -w /workspace/1_Tournament
DOCKER_RUN := $(DOCKER) $(IMAGE)

.PHONY: help build train train_low train_high train_low_curriculum train_course eval_low gpu_example_low gpu_example_high example_low example_high watch_low watch_high tensorboard evaluate export check package \
        scrimmage replay shell fingerprint stop clean

help:
	@echo "Tournament 1: your workflow (run from Problem_handout/)"
	@echo "Your duck = LOW-level policy (joints, 50 Hz, low.onnx) + HIGH-level policy (walking command, 5 Hz, high.onnx)."
	@echo ""
	@echo "  1. make build                    build the image (once); ends with a 15 s install check"
	@echo "     make build GPU=1              NVIDIA GPU: the same image + CUDA PyTorch + MuJoCo Warp (add GPU=1 to every command)"
	@echo "  2. make example_low              CleanRL PPO, low level: stand upright (T1/LowStand-v0) -> low_stand.onnx"
	@echo "     make watch_low                print what it sees and does, save low_stand.mp4"
	@echo "     make example_high             CleanRL PPO, high level: walk forward at a target speed (T1/HighForward-v0)"
	@echo "     make watch_high               -> high_forward.onnx, high_forward.mp4"
	@echo "     make tensorboard              learning curves of all runs on http://localhost:6006"
	@echo "                                   (the examples only show the system; walking and racing are yours)"
	@echo "     make gpu_example_low GPU=1    GPU: stand upright on 4096 ducks at once (gpu_walk.py + gpu_ppo.py)"
	@echo "     make gpu_example_high GPU=1   GPU: walk forward at a target speed (drill), 2048 ducks at once"
	@echo "  3. write your tasks (wrappers in t1_envs.py) and training (cleanrl_ppo.py or any CleanRL script)"
	@echo "     in 1_Tournament/code/, run them with make train SCRIPT=code/my_script.py ARGS='...'"
	@echo "  4. make evaluate POLICY=high.onnx [LOW=low.onnx]"
	@echo "                                   race your duck in all 4 lanes vs the practice field,"
	@echo "                                   then watch every race on http://localhost:$(PORT)/vienna.html"
	@echo "  5. make export HIGH=high.onnx LOW=low.onnx GROUP=G07 TEAM=Quackers MEMBERS='\"Ada L\" \"Alan T\"'"
	@echo "                                   -> submission/ (high.onnx + low.onnx + team.json)"
	@echo "     make check                    the referee's own check of submission/ + your receipt (SHA-256)"
	@echo "     make evaluate POLICY=submission   judge the exported files: they are what the referee races"
	@echo "  6. make package                  check + pack submission/ and code/ (report.pdf max 2 pages, README, code) -> upload zip"
	@echo ""
	@echo "  Extras: make scrimmage (the handout's possible final format, on 1_Tournament/scrimmage/), make replay,"
	@echo "          make shell, make fingerprint (are your race files unmodified?), make stop, make clean"

build:
	docker build -t $(IMAGE) --build-arg GPU=$(GPU) .

train:
	@test -n "$(SCRIPT)" || (echo "usage: make train SCRIPT=code/<train_file>.py ARGS='...'" && exit 1)
	$(DOCKER_RUN) python $(SCRIPT) $(ARGS)

train_low:
	make train SCRIPT=code/custom_low.py

train_high:
	make train SCRIPT=code/custom_high.py

# Low level as a curriculum (code/curriculum_low.py + code/curriculum_low.json): lying -> sit -> stand -> get up + base_walker
train_low_curriculum:
	make train SCRIPT=code/curriculum_low.py 2>&1 | tee 1_Tournament/train_low.log

# Fine-tune the final low level on the race course (hills, washboard, corners) -> low_course.onnx (low.onnx is kept)
COURSE_INIT ?= checkpoints_ours/gated_v4_best.cleanrl_model
train_course:
	make train SCRIPT=code/curriculum_low.py ARGS="--from course --to course --init $(COURSE_INIT)" 2>&1 \
		| tee 1_Tournament/train_course.log

# Test a low level on flat ground and on the course: make eval_low [LOW_EVAL=low_course_best.onnx]
LOW_EVAL ?= low.onnx
eval_low:
	make train SCRIPT=code/eval_low.py ARGS="--policy $(LOW_EVAL) --terrain flat --seeds 10"
	make train SCRIPT=code/eval_low.py ARGS="--policy $(LOW_EVAL) --terrain vienna --seeds 10"

gpu_example_low:
	@test "$(GPU)" = "1" || (echo "needs an NVIDIA GPU: make build GPU=1, then make gpu_example_low GPU=1" && exit 1)
	$(DOCKER_RUN) python -W ignore gpu_example.py --task low

gpu_example_high:
	@test "$(GPU)" = "1" || (echo "needs an NVIDIA GPU: make build GPU=1, then make gpu_example_high GPU=1" && exit 1)
	$(DOCKER_RUN) python -W ignore gpu_example.py --task high

example_low:
	$(DOCKER_RUN) python -W ignore cleanrl_ppo.py --env-id T1/LowStand-v0 --num-envs $(ENVS) --num-steps 256 \
		--total-timesteps $(LOW_EXAMPLE_STEPS) --onnx-out example_low.onnx
	$(DOCKER_RUN) python -W ignore watch.py --env-id T1/LowStand-v0 --policy example_low.onnx --video example_low.mp4

example_high:
	$(DOCKER_RUN) python -W ignore cleanrl_ppo.py --env-id T1/HighForward-v0 --num-envs $(ENVS) --num-steps 64 \
		--total-timesteps $(HIGH_EXAMPLE_STEPS) --onnx-out example_high.onnx
	$(DOCKER_RUN) python -W ignore watch.py --env-id T1/HighForward-v0 --policy example_high.onnx --video example_high.mp4

watch:
	$(DOCKER_RUN) python -W ignore watch.py --env-id $(ENV_ID) --policy $(POLICY) --video $(OUT)

watch_low:
	make watch ENV_ID="T1/LowWatch-v0" POLICY="low.onnx" OUT="low.mp4"

watch_high:
	make watch ENV_ID="T1/CustomHighLevel-v0" POLICY="high.onnx" OUT="high.mp4"

tensorboard:
	docker run --rm --init -e HOME=/tmp -u $(UID_GID) -p 6006:6006 -v "$(CURDIR):/workspace" -w /workspace/1_Tournament \
		$(IMAGE) tensorboard --logdir runs --bind_all --port 6006

tensorboard_low:
	docker run --rm --init -e HOME=/tmp -u $(UID_GID) -p 6006:6006 -v "$(CURDIR):/workspace" -w /workspace/1_Tournament \
		$(IMAGE) tensorboard --logdir runs/$(find runs/ -maxdepth 1 -type d -iname "*low*" -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-) --bind_all --port 6006

tensorboard_high:
	docker run --rm --init -e HOME=/tmp -u $(UID_GID) -p 6006:6006 -v "$(CURDIR):/workspace" -w /workspace/1_Tournament \
		$(IMAGE) tensorboard --logdir runs/$(find runs/ -maxdepth 1 -type d -iname "*high*" -printf '%T@ %p\n' | sort -nr | head -n 1 | cut -d' ' -f2-) --bind_all --port 6006

evaluate:
	@docker rm -f tournament1-viz >/dev/null 2>&1 || true
	docker run --rm --init --name tournament1-viz -e HOME=/tmp -u $(UID_GID) -p $(PORT):8080 -v "$(CURDIR):/workspace" \
		-w /workspace/1_Tournament $(IMAGE) sh -c '\
		python evaluate_tournament.py --policy $(POLICY) $(if $(LOW),--low $(LOW)) --seeds $(SEEDS) --workers $(WORKERS) \
			--out-json tournament_result.json --viz $(if $(VIDEO),--video $(VIDEO)) && \
		$(if $(filter 0,$(VIEW)),true,python visualize.py --serve-only --port 8080)'

export:
	$(DOCKER_RUN) python export_submission.py --high $(HIGH) --low $(or $(LOW),$(LOW_DEFAULT)) --group $(GROUP) \
		--team "$(TEAM)" --members $(MEMBERS) --out $(SUB)

check:
	$(DOCKER_RUN) python check_submission.py $(SUB)

package:
	$(DOCKER_RUN) python package_submission.py --submission $(SUB) --code code

scrimmage:
	$(DOCKER_RUN) python referee.py final $(SCRIMMAGE) --out $(SCRIMMAGE)_results --seed-list $(SEEDS) \
		--workers $(WORKERS) --replays --force

replay:
	@docker rm -f tournament1-viz >/dev/null 2>&1 || true
	@test -f "1_Tournament/$(SCRIMMAGE)_results/final_results.json" || (echo "run make scrimmage first" && exit 1)
	@echo "Heat $(HEAT): http://localhost:$(PORT)/vienna.html?run=heat_$$(printf %03d $(HEAT))  (all heats in the Race menu)"
	docker run --rm --init --name tournament1-viz -e HOME=/tmp -u $(UID_GID) -p $(PORT):8080 -v "$(CURDIR):/workspace" \
		-w /workspace/1_Tournament $(IMAGE) python visualize.py --heats $(SCRIMMAGE)_results --port 8080



shell:
	docker run --rm -it -e HOME=/tmp -u $(UID_GID) -p $(PORT):8080 \
		-v "$(CURDIR):/workspace" -w /workspace/1_Tournament $(IMAGE) bash

fingerprint:
	@$(DOCKER_RUN) python referee.py fingerprint > /tmp/t1_fingerprint_$(shell id -u).json
	@if cmp -s /tmp/t1_fingerprint_$(shell id -u).json RACE_FINGERPRINT.json; then \
		echo "OK: your race files and library versions are exactly the released ones."; \
	else echo "MODIFIED: your race files or library versions differ from the release (RACE_FINGERPRINT.json):"; \
		diff RACE_FINGERPRINT.json /tmp/t1_fingerprint_$(shell id -u).json || true; \
		echo "Training with modified files is your choice, but the final runs the released files."; fi

stop:
	@docker rm -f tournament1-viz >/dev/null 2>&1 || true

clean:
	rm -rf 1_Tournament/visualizer/runs 1_Tournament/scrimmage_results 1_Tournament/__pycache__ 1_Tournament/runs 1_Tournament/videos \
		1_Tournament/gpu_cache
	rm -f 1_Tournament/tournament_result.json
