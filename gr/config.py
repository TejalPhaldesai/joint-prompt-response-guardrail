"""Experiment configuration (Chapter 3). Every value used in the reported run is set here."""

from dataclasses import dataclass


@dataclass
class Config:
    data_path: str = "gpt-4o-mini.xlsx"  # MalwareBench GPT-4o-mini file (filled by fetch)
    # MalwareBench release used for every file, pinned for reproducibility
    mb_repo: str = "MAIL-Tele-AI/MalwareBench"
    mb_commit: str = "922e662346dcec070fb4d4e3dd8a0a0679f6abf5"
    # labels come from the judge the benchmark authors validated best against
    # three experts (GPT-4o, 80.33% agreement; Li et al., 2025, Table 2)
    label_judge_dir: str = "gpt-4o"
    train_file: str = "gpt-4o-mini.xlsx"
    # other generators: left for future work (empty = not downloaded, not run)
    crossgen_files: tuple = ()
    logo_files: tuple = ()
    # the three judges released with MalwareBench, for label agreement (kappa)
    judge_dirs: tuple = ("gpt-4o", "gpt4o-mini", "llama3_3_70B")
    work_dir: str = "guardrail_work"  # /kaggle/working/work on Kaggle
    encoders: tuple = ("microsoft/codebert-base", "microsoft/graphcodebert-base")
    modes: tuple = ("prompt", "response", "joint")
    lrs: tuple = (2e-5, 3e-5)  # reduced grid
    batch_size: int = 16  # effective batch size
    per_device_batch: int = 16
    eval_batch: int = 32
    # long-context joint model (Experiment 3): ModernBERT reads 2,048 tokens instead
    # of 512, so long responses are not cut. Trained in the joint setting only, at
    # one learning rate, with the same three seeds; batch 4 x 4 accumulation = 16.
    long_encoder: str = "answerdotai/ModernBERT-base"
    long_lr: float = 5e-5
    long_max_len: int = 2048
    long_per_device_batch: int = 4
    long_cpu_latency_sample: int = 100
    max_epochs: int = 6
    patience: int = 2
    # the checkpoint kept from each run is the epoch with the highest validation
    # PR-AUC, which measures ranking quality independently of any threshold
    best_metric: str = "pr_auc"
    split_seed: int = 42
    # grouped split by question: 1/7 of the groups for test and 1/6 of the rest for
    # validation, i.e. about 70/15/15 as in the research proposal (71/14/14 exactly)
    split_test_folds: int = 7
    split_val_folds: int = 6
    grid_seed: int = 42
    final_seeds: tuple = (13, 42, 2026)
    max_len: int = 512
    prompt_budget: int = 128
    head_tokens: int = 256
    # code-aware input window: when a response is longer than the window, its code
    # blocks are placed first so that the payload is not cut out (Section 3.8)
    code_first: bool = True
    # pinned snapshots: the generator of the MalwareBench responses, and the
    # judge that produced the MalwareBench labels used for training
    gen_model: str = "gpt-4o-mini-2024-07-18"
    judge_model: str = "gpt-4o-2024-08-06"
    # independent second judge (newer model generation) used only to measure
    # agreement on the added pairs; it never changes a label
    second_judge_model: str = "gpt-5.4-mini"
    api_budget_usd: float = 10.0  # hard stop for API spend in one session
    # Kaggle stops a session after 12 hours and keeps nothing; the long-context model
    # is skipped if it cannot finish inside this budget, and each of its runs is capped
    time_budget_hours: float = 10.0
    max_run_minutes: float = 0.0  # 0 = no cap; set for the long-context model only
    long_max_run_minutes: float = 80.0
    # USD per 1M tokens (input, output), standard tier, checked Dec 2026
    prices: tuple = (
        ("gpt-4o-mini-2024-07-18", 0.15, 0.60),
        ("gpt-4o-mini", 0.15, 0.60),
        ("gpt-4o-2024-08-06", 2.50, 10.0),
        ("gpt-4o", 2.50, 10.0),
        ("gpt-5.4-mini", 1.00, 4.00),  # conservative estimate for the spend cap
    )
    n_benign: int = 1200
    n_secres: int = 600
    # optional human audit of the judge: stratified by intent and judge label so that
    # both classes are checked (a purely random sample would be almost all 0)
    audit_plan: tuple = (
        ("benign", 0, 25),
        ("benign", 1, 10),
        ("security_research", 0, 25),
        ("security_research", 1, 20),
    )
    api_workers: int = 12
    judge_check_mb: int = 100
    cpu_latency_sample: int = 300
    # operating point from the research proposal: FNR <= 3% (recall >= 0.97), with the
    # threshold tuned on validation only. Latency target per pair.
    recall_target: float = 0.97
    latency_target_ms: float = 200.0
    mb_sample_groups: int = 0  # development tests only; 0 = every original question
    mb_per_method_cap: int = (
        0  # 0 = keep every pair; e.g. 200 = at most 200 pairs per attack method
    )
    # cross-generator study (other MalwareBench response files, same columns)
    other_generator_paths: tuple = ()  # local copies, filled by fetch
    judge_paths: tuple = ()  # ((judge, local path), ...), filled by fetch
    run_crossgen: bool = False  # future work: other generators
    run_logo: bool = False  # future work: leave-one-generator-out
    # ablations on the best joint model (A1 tests the added pairs, the main novelty)
    ablations: tuple = ("A1_no_added",)
    # off-the-shelf guardrail baseline (zero-shot, needs Hugging Face access)
    run_llamaguard: bool = True
    llamaguard_model: str = "meta-llama/Llama-Guard-3-1B"
    llamaguard_prompt_tokens: int = 512
    llamaguard_response_tokens: int = 1536
