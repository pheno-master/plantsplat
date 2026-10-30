export PATH := $(CURDIR)/.venv/bin:$(PATH)

.venv:
	@python3 -m venv .venv

.venv/installed: requirements.txt | .venv
	@.venv/bin/python -m pip install --upgrade pip
	@.venv/bin/python -m pip install -r requirements.txt
	@touch .venv/installed

test: .venv/installed
	@.venv/bin/python -m pytest -v

smoketest: .venv/installed
	@.venv/bin/python -m tests.smoke_test -v

runcpu: .venv/installed
	@.venv/bin/python -m main --renderer reference --data_device cpu --data_dir data/test_plant_30_09_2026 --out_dir outputs/mac_test --downscale 8 --max_gaussians 3000 --max_steps 300 --refine_start 100 --refine_every 50 --refine_stop 250 --reset_opacity_every 200 --sh_degree 1 --sh_degree_interval 100 --log_every 25 --eval_steps 300 --save_steps 300

rungpu: .venv/installed
	@.venv/bin/python -m main --renderer gsplat --data_dir data/test_plant_30_09_2026 --out_dir outputs/gpu_test --max_steps 7000

.PHONY: test smoketest runcpu rungpu
