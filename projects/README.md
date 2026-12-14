# projects/

Each folder applies the shared pipeline in [`tools/`](../tools/) to one dataset or task. A project holds its own notebooks, server run scripts, report scripts and README with results. Nothing in `tools/` or `ultralytics/` depends on a project.

| Project | Task | Contents |
|---|---|---|
| [`ppe/`](ppe/) | PPE detection on construction sites, 9 classes | notebooks, `run/` server jobs, `report/` figures and error analysis |
| [`waste/`](waste/) | Recyclable waste sorting, 3 classes | Kaggle notebooks |
| [`llm/`](llm/) | Small language models at several quantization levels | one evaluation notebook |

## Adding a project

1. Create `projects/<name>/` with a dataset YAML in Ultralytics format.
2. Copy a `common.py` from an existing project and point it at the new YAML.
3. Run the `tools/` steps in order: search, compress, quantize, eval, deploy.
4. Write `projects/<name>/README.md` with the results table and link it from the root README.
