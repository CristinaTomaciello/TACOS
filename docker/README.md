# Docker environments

Build each image on every node where jobs may run (faretra, moro232), from the repository root.
Builds do not use a GPU, so they are run directly (not via sbatch), e.g. inside byobu.

| Image         | Used for                                  | Build command |
|---------------|-------------------------------------------|---------------|
| acos_gliner25 | training notebooks (papermill)            | `docker build -t acos_gliner25 docker/acos_gliner25` |
| timing_env    | inference-time measurements (`timing/`)   | `docker build -t timing_env docker/timing_env` |
| caca_env      | CACA baseline (torch 1.7.1, CUDA 11.0)    | `docker build -t caca_env docker/caca_env` |
| mvp_env       | MvP baseline (torch 1.12.1, CUDA 11.6)    | `docker build -t mvp_env docker/mvp_env` |

Each folder also contains the SLURM script used to launch the jobs (`run_*.sh`), e.g.:

    sbatch run_docker.sh pipeline_gliner25/notebooks/<notebook>.ipynb
    sbatch -w moro232 --exclude=deeplearn2 run_timing.sh bash run_all_timing.sh
    sbatch run_caca.sh python run.py --dataset restaurant --epochs 200 --filter_a 0.9 --train_batch_size 8 --accumulation_steps 2
    sbatch run_mvp.sh train rest16

Note: run_caca.sh and run_mvp.sh mount ~/project_other (CACA and MvP code); edit PHYS_DIR if the code is elsewhere.

Cleanup after use: `docker rm` the containers, `docker rmi` the images, then `docker system prune -f`.
