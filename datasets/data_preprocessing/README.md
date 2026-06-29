# R2Seg Data Preprocessing Guide

This guide walks you through the complete data preparation pipeline for R2Seg, from downloading raw data to generating the final sampled test dataset.

---

## 📥 Step 1: Download Raw Data

Refer to the `datainfo.xlsx` file for detailed instructions on where to obtain the raw datasets. Follow the links and download all required data to your local machine.

---

## 🧊 Step 2: Prepare Tumor Segmentation Dataset (3D Scans)

This step converts the raw 3D medical scans into a structured format for tumor segmentation.

### Configuration

Set the following paths in your environment or script:

```python
root_data_dir = "/Path/to/data"          # Path to your downloaded raw data
data_out_dir  = "/Path/to/R2Seg_TumorSegmentation"  # Output directory
```

### Run the Script

```bash
python prepare_R2Seg_TumorSegmentation_dataset.py
```

### Output Structure

After successful execution, you will find 11 cancer-specific datasets under `R2Seg_TumorSegmentation`:

```
R2Seg_TumorSegmentation/
├── Bladder_Tumor_00/
├── Breast_Tumor_00/
├── Cervix_Tumor_00/
├── Colon_Tumor_00/
├── Kidney_Tumor_00/
├── Liver_Tumor_00/
├── Lung_Tumor_00/
├── Lung_Tumor_01/
├── Pancreas_Tumor_00/
├── Prostate_Tumor_00/
└── Uterus_Tumor_00/
```

> **Note:** We have provided data splitting. Each folder contains a `dataset.json` file that defines the scan-level train/test splits. These splits are used consistently across all subsequent preprocessing steps.

---

## 🖼️ Step 3: Prepare BiomedParse Dataset (2D Slices)

This step extracts 2D slices from the 3D volumes, formatted specifically for fine-tuning BiomedParse.

### Configuration

```python
root_dir   = "/Path/to/R2Seg_TumorSegmentation"      # Output from Step 2
output_dir = "/Path/to/BiomedParse_TumorSegmentation" # Output for 2D slices
```

### Run the Script

```bash
python prepare_biomedparse_TumorSegmentation_dataset.py
```

> **Important:** This dataset is used **exclusively** for fine-tuning the BiomedParse model. It is not used for R2Seg evaluation.

---

## 🧪 Step 4: Prepare R2Seg Test Dataset (Balanced Sampling)

This step generates a balanced, sampled test set from the 2D slices, which is used for evaluating R2Seg's performance.

### Configuration

```python
root_dir   = "/Path/to/R2Seg_TumorSegmentation"              # Output from Step 2
output_dir = "/Path/to/R2Seg_TumorSegmentation_Sampled_Test" # Output for sampled test set
```

### Run the Script

```bash
python prepare_R2Seg_TumorSegmentation_sampled_test_dataset.py
```

### Output

This script produces the final **balanced sampled test dataset** used in the R2Seg evaluation pipeline.

---

## 📋 Summary of Outputs

| Step   | Output Directory                        | Purpose                                                          |
| :----- | :-------------------------------------- | :--------------------------------------------------------------- |
| Step 2 | `R2Seg_TumorSegmentation/`              | Structured 3D tumor segmentation datasets with train/test splits |
| Step 3 | `BiomedParse_TumorSegmentation/`        | 2D slices for BiomedParse fine-tuning                            |
| Step 4 | `R2Seg_TumorSegmentation_Sampled_Test/` | Balanced 2D test set for R2Seg evaluation                        |

---

## ⚠️ Notes

- Make sure all paths use absolute paths (or relative paths with care) to avoid file-not-found errors.
- Ensure you have sufficient disk space, as medical imaging datasets can be large.
- Run the steps in order, as each subsequent step depends on the output of the previous one.
