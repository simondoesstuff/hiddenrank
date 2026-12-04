import re


configfile: "config/emergence.yaml"

preset = config["preset"]
settings = config["presets"][preset]
integration = config["integration"]
integrator = config["integrations"][integration]
run = config.get("run", preset if integration == "discrete" else f"{preset}-{integration}")
if not isinstance(run, str) or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]*", run) is None:
    raise ValueError("The run name must contain only letters, digits, hyphens, and underscores")

root = f"data/emergence/{run}"
case = root + "/{task}/k-{k}/depth-{depth}/width-{width}/seed-{seed}"
results = [
    path
    for task in settings.get("tasks", config["tasks"])
    for path in expand(
        case + "/perturbations.csv",
        task=task,
        k=settings.get("k", config["k"])[task],
        depth=settings.get("depths", [1]),
        width=settings["widths"],
        seed=settings["seeds"],
    )
]
model_sources = ["src/experiments/tasks.py", "src/experiments/train.py"]
python_environment = ["pyproject.toml", "uv.lock"]

shell.prefix(
    "export JAX_PLATFORMS=cpu OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 "
    "VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 MPLBACKEND=Agg; "
)

wildcard_constraints:
    task="flipflop|inner_product",
    k=r"[1-9]\d*",
    depth=r"[1-9]\d*",
    width=r"\d+",
    seed=r"\d+",


rule all:
    input:
        root + "/rank_scaling.csv",
        root + "/rank_scaling.png",


rule train:
    input:
        model_sources,
        python_environment,
    output:
        protected(case + "/model.npz"),
    log:
        case + "/train.log",
    params:
        steps=lambda wc: config["steps"][wc.task],
        alpha=integrator["alpha"],
        substeps=integrator["substeps"],
        learning_rate=config["learning_rate"],
        updates=lambda wc: settings["updates"][wc.task],
        batch_size=settings["batch_size"],
        validation_size=settings["validation_size"],
    shell:
        "uv run --no-sync --no-cache python -m src.experiments.train "
        "--task {wildcards.task:q} --width {wildcards.width} --depth {wildcards.depth} "
        "--seed {wildcards.seed} "
        "--k {wildcards.k} --steps {params.steps} --alpha {params.alpha} --substeps {params.substeps} "
        "--learning-rate {params.learning_rate} "
        "--updates {params.updates} --batch-size {params.batch_size} "
        "--validation-size {params.validation_size} --output {output:q} > {log:q} 2>&1"


rule analyze:
    input:
        checkpoint=rules.train.output,
        sources=model_sources + ["src/experiments/analyze.py", "src/experiments/decompose.py"],
    output:
        case + "/perturbations.csv",
    log:
        case + "/analyze.log",
    params:
        samples=settings["samples"],
        repeats=settings["repeats"],
        ranks=lambda wc: ",".join(str(rank) for rank in settings["ranks"] if rank < int(wc.width)) or "0",
        noise=",".join(map(str, settings["noise"])),
    shell:
        "uv run --no-sync --no-cache python -m src.experiments.analyze "
        "--checkpoint {input.checkpoint:q} --samples {params.samples} --repeats {params.repeats} "
        "--ranks {params.ranks:q} --noise {params.noise:q} --output {output:q} > {log:q} 2>&1"


rule summarize:
    input:
        cases=results,
        source="src/experiments/summarize.py",
    output:
        csv=root + "/rank_scaling.csv",
        plot=root + "/rank_scaling.png",
    log:
        root + "/summarize.log",
    shell:
        "uv run --no-sync --no-cache python -m src.experiments.summarize "
        "--inputs {input.cases:q} --output {output.csv:q} --plot {output.plot:q} > {log:q} 2>&1"
