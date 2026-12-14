# Module 3 CodeBERT Teacher on Colab

This flow is for heavy relation-teacher labeling on Google Colab GPU.

## When to use it
- `relation_dataset.jsonl` is large enough that local CPU labeling is slow
- you want CodeBERT teacher labels before retraining the relation student

## Local Step 1: Build the relation dataset

From the EvidenceChain root:

```powershell
python -m module3.training.relation_dataset_builder --chains polkadot --output module3\training\artifacts\student_polkadot\relation_dataset.jsonl
```

This produces:

- `module3/training/artifacts/student_polkadot/relation_dataset.jsonl`

## Colab Step 2: Run the notebook

Open:

- [module3/codebert_relation_colab.ipynb](/C:/EvidenceChain/module3/codebert_relation_colab.ipynb)

In Colab:

1. Set runtime to GPU
2. Run the install cell
3. Upload `relation_dataset.jsonl`
4. Run the labeling cell
5. Download `relation_dataset_teacher.jsonl`

The notebook writes:

- `/content/relation_dataset_teacher.jsonl`

## Local Step 3: Train the relation student

After downloading the teacher-labeled dataset back to the workspace:

```powershell
python -m module3.training.train_relation_student --dataset module3\training\artifacts\student_polkadot\relation_dataset_teacher.jsonl --artifacts-dir module3\training\artifacts\student_polkadot
```

This refreshes:

- `relation_model.pkl`
- `relation_metrics.json`

## Local Step 4: Run Module 3 with the student model

```powershell
python module3\pipeline.py --blockchain-name polkadot --relation-model student --relation-artifacts-dir module3\training\artifacts\student_polkadot
```

## Notes
- The Colab notebook uses `microsoft/codebert-base`
- Teacher labels are only as good as the candidate relation rows built locally
- If GPU is unavailable, the notebook still runs on CPU, but it will be slower
