import subprocess
import os


def clear_tune_files():
    os.makedirs("tune_files", exist_ok=True)
    files = [f"cuda_{i}.sh" for i in range(8)]
    for f in files:
        open(f"tune_files/{f}", "w").close()
    for f in files:
        with open(f"tune_files/{f}", "a") as f:
            f.write(
                f"conda activate stenosis\nexport PYTHONPATH='/home/nikolac/non-invasive-stenosis-cls:/home/nikolac/non-invasive-stenosis-cls/ecg/otis'\nexport HF_TOKEN='<YOUR_HF_TOKEN>'\nexport CUBLAS_WORKSPACE_CONFIG=:4096:8\n"
            )
    print("Tune files cleared!")


def create_tune_files(
    commands,lrs,gpus_to_use
):
    if isinstance(lrs[0], float):
        lrs = [lrs]*len(commands)
    run_count = 0
    gpus_to_use = [gpus_to_use] if isinstance(gpus_to_use, int) else gpus_to_use
    for ind, command in enumerate(commands):
        for lr in lrs[ind]:
                    gpu = gpus_to_use[run_count % len(gpus_to_use)]
                    if isinstance(gpu, list):
                        gpu = ",".join(map(str, gpu))
                    run_count += 1
                    ready_command = " ".join(
                        [
                            f"CUDA_VISIBLE_DEVICES={gpu}",
                            "python train.py",
                            command,
                            f"optim.lr={lr}",
                            "\n",
                        ]
                    )

                    with open(f"tune_files/cuda_{gpu}.sh", "a") as f:
                        f.write(ready_command)

    print("New tune files created!")


def run_tune_files(gpus_to_use: int):
    print(f"Running tune files on {gpus_to_use} GPUs...")
    for i in gpus_to_use:
        subprocess.run(
            [
                "tmux",
                "new-session",
                "-d",
                "-s",
                f"nif-cuda-{i}",
                f"source tune_files/cuda_{i}.sh",
            ]
        )


if __name__ == "__main__":
    gpus_to_use = [0,1,6,7]
    lrs = [3e-4,1e-4, 3e-5] # [3e-4,1e-4, 3e-5,1e-5]
    clear_tune_files()
    commands = [
                'data.lab_results_selection=ALL approach=ECG_LORA  suffix=__ECG_LORA_ALL_TESTS',
                'data.lab_results_selection=ALL approach=CONCAT  suffix=__CONCAT_ALL_TESTS',
                'data.lab_results_selection=ALL approach=CONCAT_FUSER_LORA  suffix=__CONCAT_FUSER_LORA_ALL_TESTS',
                'data.lab_results_selection=ALL approach=ADAPTERS  suffix=__ADAPTERS_ALL_TESTS',
                'data.lab_results_selection=ALL approach=ADAPTERS_CONCAT_FUSER  suffix=__ADAPTERS_CONCAT_FUSER_ALL_TESTS',
                
                'data.lab_results_selection=ALL data.source=KLINIKUM approach=ECG_LORA  suffix=__ECG_LORA_ALL_TESTS',
                'data.lab_results_selection=ALL data.source=KLINIKUM approach=CONCAT  suffix=__CONCAT_ALL_TESTS',
                'data.lab_results_selection=ALL data.source=KLINIKUM approach=CONCAT_FUSER_LORA  suffix=__CONCAT_FUSER_LORA_ALL_TESTS',
                'data.lab_results_selection=ALL data.source=KLINIKUM approach=ADAPTERS  suffix=__ADAPTERS_ALL_TESTS',
                'data.lab_results_selection=ALL data.source=KLINIKUM approach=ADAPTERS_CONCAT_FUSER  suffix=__ADAPTERS_CONCAT_FUSER_ALL_TESTS',
                                
                                
                
                ]
    create_tune_files(commands=commands, lrs=lrs, gpus_to_use=gpus_to_use)
    run_tune_files(gpus_to_use)
