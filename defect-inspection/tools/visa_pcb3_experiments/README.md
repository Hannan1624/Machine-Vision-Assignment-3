# Infrared board (PCB3) experiment scripts

Adnan's scripts for the stage 2 experiments in the report: presence boxes, z-score limits, hysteresis, PatchCore
bank size, classifier and feature choices, nested tuning and the size-error measurement. They are kept as a record
of the testing. Each script finds the project folder by itself, so it can be run from anywhere. Most of them read
cached step 1-5 results from a `cache/` folder next to the scripts, which the first experiment of a series
(exp_presence.py or exp_bank.py) writes; they need the PCB3 photos in data/ and take minutes to an hour each. The final choices are in the `visa_pcb3` entry of `config.yaml`.
