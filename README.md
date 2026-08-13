# ITUNet-for-PICAI-2022-Challenge

This is the method used by Swangeese Team in PICAI2022 challenge.

This method first uses preprocess to complete the data preprocessing, and the tools are mainly official tools, provided by Saha et al. 
 
Then the classification network and segmentation network are trained respectively. The classification network is EfficientNet-b5, while the segmentation network is ITUNet.
Please note that in the process of generating pseudo labels, the classification network is needed to assist ITUNet to predict. 
 
After training all networks, copy the optimal weights to the weight folder to be submitted, and then rename them. The submitted method still refers to the official method provided by Saha et al., which can be referred to [U-Net (semi-supervised)](https://github.com/DIAGNijmegen/picai_unet_semi_supervised_gc_algorithm).

## Local setup

Create and activate a virtual environment, then install the project:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python -m pip install -e .
```

For a lightweight verification environment that only runs the new entrypoint tests, install pytest and perform an editable install without pulling the heavyweight medical-imaging stack:

```bash
python -m pip install pytest
python -m pip install -e . --no-deps
```

## Pipeline entrypoints

The repository is organized as four top-level training/inference stages plus preprocessing:

1. `preprocess/preprocess.py`
2. `step_1_supervised_classification.py`
3. `step_2_supervised_segmentation.py`
4. `step_3_prepare_detection_data.py`
5. `step_4_semi_supervised_segmentation.py`

Each script accepts local paths directly and also honors the SageMaker-style `SM_CHANNEL_*` and `SM_MODEL_DIR` environment variables used in the original training setup.

### Expected flow

```text
raw images + labels
  -> preprocess/preprocess.py
  -> preprocessed classification data + segmentation data
  -> step_1_supervised_classification.py
  -> step_2_supervised_segmentation.py
  -> step_3_prepare_detection_data.py
  -> step_4_semi_supervised_segmentation.py
```

### Example commands

Preprocess:

```bash
python preprocess/preprocess.py \
  --workdir /tmp/itunet-work \
  --imagesdir /path/to/images \
  --labelsdir /path/to/labels \
  --outputdir /path/to/preprocessed
```

Train supervised classification:

```bash
python step_1_supervised_classification.py \
  --workdir /tmp/itunet-work \
  --preprocesseddir /path/to/preprocessed \
  --checkpointsdir /tmp/itunet-checkpoints \
  --outputdir /tmp/itunet-output \
  --folds 1
```

Train supervised segmentation:

```bash
python step_2_supervised_segmentation.py \
  --workdir /tmp/itunet-work \
  --preprocesseddir /path/to/preprocessed \
  --checkpointsdir /tmp/itunet-checkpoints \
  --outputdir /tmp/itunet-output \
  --folds 1
```

Prepare detection data:

```bash
python step_3_prepare_detection_data.py \
  --workdir /tmp/itunet-work \
  --preprocesseddir /path/to/preprocessed \
  --supervisedweightsdir /path/to/weights \
  --outputdir /tmp/itunet-output
```

Train semi-supervised segmentation:

```bash
python step_4_semi_supervised_segmentation.py \
  --workdir /tmp/itunet-work \
  --preprocesseddir /path/to/detection-data \
  --checkpointsdir /tmp/itunet-checkpoints \
  --outputdir /tmp/itunet-output \
  --folds 1
```

## Lightweight end-to-end tests

The test suite in `tests/test_e2e_entrypoints.py` verifies that each main script can:

- parse CLI arguments,
- create its working/output directories,
- call the expected orchestration functions in order, and
- export the expected checkpoint or downstream handoff paths.

The tests intentionally stub heavy dependencies such as `torch`, `SimpleITK`, and `picai_prep`, so they do **not** require the full PI-CAI dataset or a GPU.

Run the lightweight verification suite with:

```bash
python -m pytest -q tests/test_e2e_entrypoints.py
```

## Reference

● Kan H, Shi J, Zhao M, et al. ITUnet: Integration Of Transformers And Unet For Organs-At-Risk Segmentation[C]//2022 44th Annual International Conference of the IEEE Engineering in Medicine & Biology Society (EMBC). IEEE, 2022: 2123-2127.

● A. Saha, J. J. Twilt, J. S. Bosma, B. van Ginneken, D. Yakar, M. Elschot, J. Veltman, J. J. Fütterer, M. de Rooij, H. Huisman, "Artificial Intelligence and Radiologists at Prostate Cancer Detection in MRI: The PI-CAI Challenge (Study Protocol)", DOI: 10.5281/zenodo.6667655
