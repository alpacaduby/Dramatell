# Causal Chain Pipeline

This repository contains a multi-stage pipeline for processing hierarchical caption data and building higher-level causal/event groups across several abstraction levels.

The codebase is organized as sequential steps such as:

- `step1_data_process`
- `step1_2_translation`
- `step2_implicit_info`
- `step3_summary_l2brief_to_S1`
- `step4_summary_S1_to_S2`
- `step5_summary_S2_to_S3`
- `step6_summary_S3_to_S4`
- `step7_find_related_S4`
- `step8_map_topdown`
- `step9_find_related_S2`
- `step10_find_related_S1_based_on_S4_tmp`
- `step11_find_related_S1_based_on_S2_tmp`
- `step12_find_related_l2_based_on_S2_tmp`
- `step13_find_related_l2_based_on_S4`
- `step14_find_related_l2_obj_based_on_S4`
- `step15_gather_group`

## What This Repository Does

At a high level, the pipeline:

1. Reads a hierarchical caption dataset.
2. Splits and normalizes multi-level event descriptions.
3. Extracts implicit/background-related information.
4. Builds summaries from lower-level events to higher-level groups (`L2 -> S1 -> S2 -> S3 -> S4`).
5. Finds related events/groups across levels.
6. Builds top-down mappings between summary levels.
7. Gathers final grouped outputs.

## Environment Setup

The repository is mainly a collection of Python scripts plus Windows batch files used to launch them.

Recommended environment:

- OS: Windows
- Python: 3.10 or newer
- Shell: `cmd` or PowerShell

Create and activate a virtual environment:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

Install the minimum known dependency:

```powershell
pip install openai
```

Notes:

- Most scripts use Python standard library modules such as `json`, `argparse`, `os`, and `multiprocessing`.
- This repository does not currently include a unified `requirements.txt`.
- If a script reports a missing package, install only that package into the same virtual environment.

## Data Layout

The scripts expect:

- an input dataset JSON under a dataset directory such as `bench_datasets\...`
- step-by-step intermediate outputs under a result directory such as `causal_chain\test_v6\result\...`

In practice, each run is tied to one dataset name, and every step reads outputs from earlier steps and writes a new subdirectory for the next step.

## API and Security

Some scripts call external LLM APIs. Do not hardcode secrets in source files or documentation.

Recommended approach:

```powershell
$env:OPENAI_API_KEY="your_api_key_here"
```

Or configure your own environment variable / secret management workflow before running the scripts.

Important:

- Do not commit API keys.
- Do not put user-specific paths, tokens, account names, or internal URLs into public documentation.
- If a batch file contains placeholder arguments like `--api-key ""`, replace them locally at runtime through environment configuration or your own private launch wrapper.

## Recommended Run Order

This repository is intended to run step by step. The reference workflow is a long batch pipeline that executes many scripts in sequence, with some validation and rerun points between stages.

Recommended high-level order:

1. `step1_data_process`
2. `step2_implicit_info`
3. `step3_summary_l2brief_to_S1`
4. `step4_summary_S1_to_S2`
5. `step5_summary_S2_to_S3`
6. `step6_summary_S3_to_S4`
7. `step7_find_related_S4`
8. `step8_map_topdown`
9. `step9_find_related_S2`
10. `step14_find_related_l2_obj_based_on_S4`
11. `step15_gather_group`

## Example: How to Run a Step

Many steps already include `.bat` launchers. For example, a step-1 launcher follows this pattern:

```bat
python step1_data_process\v2.py ^
    --input_path <dataset_json> ^
    --l4_detail_output <result_dir>\step1_data_process\l4_detail.json ^
    --l4_idx_output <result_dir>\step1_data_process\l4_detail_idxlist.json ^
    --l3_detail_output <result_dir>\step1_data_process\l3_detail.json ^
    --l3_brief_output <result_dir>\step1_data_process\l3_brief.json ^
    --l3_idx_output <result_dir>\step1_data_process\l3_detail_idxlist.json ^
    --l2_detail_output <result_dir>\step1_data_process\l2_detail.json ^
    --l2_idx_output <result_dir>\step1_data_process\l2_detail_idxlist.json ^
    --l2_brief_output <result_dir>\step1_data_process\l2_brief.json
```

An LLM-based step typically follows this pattern:

```bat
python step2_implicit_info\step2_summary_implicit_info\v1_allbg.py ^
    --input_dir <previous_step_output_dir> ^
    --output-dir <current_step_output_dir> ^
    --base-url <your_api_base_if_needed> ^
    --model <your_model_name> ^
    --max-workers 20
```

## Running the Full Pipeline

The referenced external workflow uses a chained batch process with the following characteristics:

- each major stage is launched explicitly
- some stages are wrapped by a repeat-run script for retrying unstable API tasks
- some stages include check scripts
- some check scripts can trigger reruns from a labeled restart point

You can replicate that pattern in this repository by creating a single orchestration batch file that:

1. runs each step in order
2. checks whether expected outputs were generated
3. reruns API-heavy stages when needed
4. resumes from the failed stage instead of restarting everything

## Practical Execution Advice

- Start with one dataset only.
- Verify each output directory before moving to the next step.
- Keep step outputs separated by dataset name.
- For API-heavy steps, begin with a smaller worker count if you hit rate limits.
- Preserve intermediate files; later steps depend on them.

## Suggested Validation Strategy

After each major step, verify:

- expected JSON files were created
- file counts match expectations
- outputs are non-empty
- IDs and mappings are consistent with the previous stage

For final gathering steps such as `step15_gather_group`, verify that the produced grouped JSON files contain:

- the expected source level
- the expected content type
- a non-empty `group_info` structure

## Common Issues

### 1. Missing Python package

Install the missing package in the active virtual environment:

```powershell
pip install <package_name>
```

### 2. Path not found

Check:

- dataset input path
- result output path
- whether the previous step completed successfully

### 3. API request failures

Reduce concurrency, retry the failed stage, and confirm:

- API key is configured correctly
- base URL is valid for your environment
- model name is available

### 4. Partial outputs

If a step produced incomplete files, rerun only that step after fixing the issue. Do not delete earlier valid results unless you intentionally want a clean restart.

## Reproducibility

For cleaner reproduction, it is recommended to maintain your own local runner script that records:

- dataset name
- input path
- output root
- model name
- worker count
- retry policy

This keeps execution consistent without exposing private configuration in the repository.

## Disclaimer

This README intentionally omits any user-specific information, private endpoints, API keys, and personal filesystem details. Configure those locally in your own environment before running the pipeline.
