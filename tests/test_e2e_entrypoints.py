import json
import sys
from pathlib import Path

from conftest import REPO_ROOT, import_fresh, stub_module


def test_supervised_classification_main_exports_checkpoint(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(REPO_ROOT))

    workdir = tmp_path / "work"
    preprocessed = tmp_path / "preprocessed"
    outputdir = tmp_path / "output"
    checkpoints = tmp_path / "checkpoints"

    init_trainer = {"device": "3"}
    setup_trainer = {}
    trainer_calls = []

    class FakeNet:
        def parameters(self):
            return []

    class FakeClassifier:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.net = FakeNet()

        def trainer(self, **kwargs):
            trainer_calls.append(kwargs.copy())
            fold_dir = Path(kwargs["output_dir"]) / f"fold{kwargs['cur_fold']}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            (fold_dir / "epoch:1-loss:0.1.pth").write_text("classification")
            return 0.2, 0.8

    def fake_csv_reader_single(path, key_col=None, value_col=None):
        assert path == preprocessed / "classification" / "picai_illness_3c.csv"
        assert key_col == "id"
        assert value_col == "label"
        return {
            "/output/case_001.npy": 1,
            "/output/case_002.npy": 0,
        }

    def fake_get_cross_validation(path_list, fold_num, current_fold):
        assert fold_num == 5
        assert current_fold == 1
        assert all(str(path).startswith(str(preprocessed)) for path in path_list)
        return path_list[:1], path_list[1:]

    stub_module(monkeypatch, "numpy", mean=lambda values: sum(values) / len(values))
    stub_module(
        monkeypatch,
        "classification.config",
        FOLD_NUM=5,
        INIT_TRAINER=init_trainer,
        SETUP_TRAINER=setup_trainer,
        TASK="picai",
        VERSION="v0",
    )
    stub_module(
        monkeypatch,
        "classification.data_utils.csv_reader",
        csv_reader_single=fake_csv_reader_single,
    )
    stub_module(
        monkeypatch,
        "classification.run",
        get_cross_validation=fake_get_cross_validation,
        get_parameter_number=lambda net: {"Total": 0, "Trainable": 0},
    )
    stub_module(monkeypatch, "classification.trainer", Classifier=FakeClassifier)
    stub_module(
        monkeypatch,
        "classification.utils",
        get_weight_path=lambda ckpt_dir: str(next(Path(ckpt_dir).glob("*.pth"))),
    )

    module = import_fresh("step_1_supervised_classification")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "step_1_supervised_classification.py",
            "--workdir",
            str(workdir),
            "--preprocesseddir",
            str(preprocessed),
            "--outputdir",
            str(outputdir),
            "--checkpointsdir",
            str(checkpoints),
            "--folds",
            "1",
        ],
    )

    module.main()

    assert init_trainer["device"] == "0"
    assert trainer_calls
    assert trainer_calls[0]["train_path"] == [preprocessed / "case_001.npy"]
    assert trainer_calls[0]["val_path"] == [preprocessed / "case_002.npy"]
    assert (outputdir / "ckpt/picai/v0/fold1.pth").read_text() == "classification"


def test_supervised_segmentation_main_exports_checkpoint(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(REPO_ROOT))

    workdir = tmp_path / "work"
    preprocessed = tmp_path / "preprocessed"
    outputdir = tmp_path / "output"
    checkpoints = tmp_path / "checkpoints"
    data_2d = preprocessed / "segmentation" / "segdata" / "data_2d"
    data_2d.mkdir(parents=True)
    for name in ("case1_slice0.hdf5", "case2_slice0.hdf5"):
        (data_2d / name).write_text("stub")

    init_trainer = {"device": "3"}
    setup_trainer = {}
    trainer_calls = []

    class FakeNet:
        def parameters(self):
            return []

    class FakeSemanticSeg:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.net = FakeNet()

        def trainer(self, **kwargs):
            trainer_calls.append(kwargs.copy())
            fold_dir = Path(kwargs["output_dir"]) / f"fold{kwargs['cur_fold']}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            (fold_dir / "epoch:1-loss:0.1.pth").write_text("segmentation")

    def fake_get_cross_validation_by_sample(path_list, fold_num, current_fold):
        assert fold_num == 5
        assert current_fold == 1
        return path_list[:1], path_list[1:]

    stub_module(
        monkeypatch,
        "segmentation.config",
        FOLD_NUM=5,
        INIT_TRAINER=init_trainer,
        PHASE="seg",
        SETUP_TRAINER=setup_trainer,
        VERSION="itunet_d24",
    )
    stub_module(
        monkeypatch,
        "segmentation.run",
        get_cross_validation_by_sample=fake_get_cross_validation_by_sample,
        get_parameter_number=lambda net: {"Total": 0, "Trainable": 0},
    )
    stub_module(monkeypatch, "segmentation.trainer", SemanticSeg=FakeSemanticSeg)
    stub_module(
        monkeypatch,
        "segmentation.utils",
        get_weight_path=lambda ckpt_dir: str(next(Path(ckpt_dir).glob("*.pth"))),
    )

    module = import_fresh("step_2_supervised_segmentation")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "step_2_supervised_segmentation.py",
            "--workdir",
            str(workdir),
            "--preprocesseddir",
            str(preprocessed),
            "--outputdir",
            str(outputdir),
            "--checkpointsdir",
            str(checkpoints),
            "--folds",
            "1",
        ],
    )

    module.main()

    assert init_trainer["device"] == "0"
    assert trainer_calls
    assert trainer_calls[0]["train_path"] == [str(data_2d / "case1_slice0.hdf5")]
    assert trainer_calls[0]["val_path"] == [str(data_2d / "case2_slice0.hdf5")]
    assert (outputdir / "ckpt/seg/itunet_d24/fold1.pth").read_text() == "segmentation"


def test_prepare_detection_data_main_runs_pipeline(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(REPO_ROOT))

    workdir = tmp_path / "work"
    preprocessed = tmp_path / "preprocessed"
    outputdir = tmp_path / "output"
    weightsdir = tmp_path / "weights"
    calls = []

    class FakeConfig:
        version = "stub_version"

    def fake_predict_test5c(**kwargs):
        calls.append(("predict_test5c", kwargs))

    def fake_save_npy(**kwargs):
        calls.append(("save_npy", kwargs))

    def fake_vote_dir(**kwargs):
        calls.append(("vote_dir", kwargs))

    def fake_postprocess(**kwargs):
        calls.append(("postprocess", kwargs))

    def fake_make_semidata(**kwargs):
        calls.append(("make_semidata", kwargs))

    stub_module(monkeypatch, "classification.cls_data", predict_test5c=fake_predict_test5c)
    stub_module(monkeypatch, "segmentation.make_dataset", make_semidata=fake_make_semidata)
    stub_module(
        monkeypatch,
        "segmentation.predict_2d",
        Config=FakeConfig,
        postprecess=fake_postprocess,
        save_npy=fake_save_npy,
        vote_dir=fake_vote_dir,
    )

    module = import_fresh("step_3_prepare_detection_data")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "step_3_prepare_detection_data.py",
            "--workdir",
            str(workdir),
            "--preprocesseddir",
            str(preprocessed),
            "--supervisedweightsdir",
            str(weightsdir),
            "--outputdir",
            str(outputdir),
        ],
    )

    module.main()

    assert [name for name, _ in calls] == [
        "predict_test5c",
        "save_npy",
        "vote_dir",
        "postprocess",
        "make_semidata",
    ]
    assert calls[-1][1]["seg_dir"] == workdir / "segout/segmentation_result"
    assert calls[-1][1]["csv_path"] == workdir / "test_3c.csv"


def test_semi_supervised_segmentation_main_exports_checkpoint(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(REPO_ROOT))

    workdir = tmp_path / "work"
    preprocessed = tmp_path / "preprocessed"
    outputdir = tmp_path / "output"
    checkpoints = tmp_path / "checkpoints"
    data_2d = preprocessed / "data_2d"
    data_3d = preprocessed / "data_3d"
    data_2d.mkdir(parents=True)
    data_3d.mkdir(parents=True)
    for name in ("case1_slice0.hdf5", "case2_slice0.hdf5"):
        (data_2d / name).write_text("stub")
        (data_3d / name).write_text("stub")

    init_trainer = {"device": "3", "num_classes": 2}
    setup_trainer = {}
    trainer_calls = []

    class FakeNet:
        def parameters(self):
            return []

    class FakeSemanticSeg:
        def __init__(self, **kwargs):
            self.kwargs = kwargs
            self.net = FakeNet()

        def trainer(self, **kwargs):
            trainer_calls.append(kwargs.copy())
            fold_dir = Path(kwargs["output_dir"]) / f"fold{kwargs['cur_fold']}"
            fold_dir.mkdir(parents=True, exist_ok=True)
            (fold_dir / "epoch:1-loss:0.1.pth").write_text("semi-supervised")

    def fake_get_cross_validation_by_sample(path_list, fold_num, current_fold):
        assert fold_num == 5
        assert current_fold == 1
        return path_list[:1], path_list[1:]

    stub_module(
        monkeypatch,
        "segmentation.config",
        FOLD_NUM=5,
        INIT_TRAINER=init_trainer,
        SETUP_TRAINER=setup_trainer,
        VERSION="itunet_d24",
    )
    stub_module(
        monkeypatch,
        "segmentation.run",
        get_cross_validation_by_sample=fake_get_cross_validation_by_sample,
        get_parameter_number=lambda net: {"Total": 0, "Trainable": 0},
    )
    stub_module(monkeypatch, "segmentation.trainer", SemanticSeg=FakeSemanticSeg)
    stub_module(
        monkeypatch,
        "segmentation.utils",
        get_weight_path=lambda ckpt_dir: str(next(Path(ckpt_dir).glob("*.pth"))),
    )

    module = import_fresh("step_4_semi_supervised_segmentation")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "step_4_semi_supervised_segmentation.py",
            "--workdir",
            str(workdir),
            "--preprocesseddir",
            str(preprocessed),
            "--outputdir",
            str(outputdir),
            "--checkpointsdir",
            str(checkpoints),
            "--folds",
            "1",
        ],
    )

    module.main()

    assert init_trainer["device"] == "0"
    assert init_trainer["num_classes"] == 3
    assert trainer_calls
    assert trainer_calls[0]["val_ap"] == [str(data_3d / "case2_slice0.hdf5")]
    assert (outputdir / "ckpt/detect/itunet_d24/fold1.pth").read_text() == "semi-supervised"


def test_preprocess_main_runs_conversion_pipeline(monkeypatch, tmp_path):
    monkeypatch.syspath_prepend(str(REPO_ROOT))

    workdir = tmp_path / "work"
    imagesdir = tmp_path / "images"
    labelsdir = tmp_path / "labels"
    outputdir = tmp_path / "output"
    annotations_dir = labelsdir / "csPCa_lesion_delineations" / "human_expert" / "resampled"
    imagesdir.mkdir()
    annotations_dir.mkdir(parents=True)
    (imagesdir / "patient-a").mkdir()
    (labelsdir / "notes").mkdir()

    calls = {}

    class FakeConverter:
        def __init__(self, **kwargs):
            calls["converter_init"] = kwargs

        def convert(self):
            calls["converter_convert"] = True
            base_dir = outputdir / "nnUNet_raw_data" / "Task2201_picai_baseline"
            (base_dir / "imagesTr").mkdir(parents=True, exist_ok=True)
            (base_dir / "labelsTr").mkdir(parents=True, exist_ok=True)

    def fake_generate_mha2nnunet_settings(**kwargs):
        calls["settings"] = kwargs
        output_path = Path(kwargs["output_path"])
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps({"task": kwargs["task"]}))

    def fake_make_data(**kwargs):
        calls["make_data"] = kwargs

    def fake_make_segdata(**kwargs):
        calls["make_segdata"] = kwargs

    stub_module(monkeypatch, "SimpleITK", ReadImage=lambda path: path)
    stub_module(
        monkeypatch,
        "picai_prep",
        MHA2nnUNetConverter=FakeConverter,
        atomic_image_write=lambda scan, path, mkdir=False: None,
    )
    stub_module(
        monkeypatch,
        "picai_prep.examples.mha2nnunet.picai_archive",
        generate_mha2nnunet_settings=fake_generate_mha2nnunet_settings,
    )
    stub_module(
        monkeypatch,
        "picai_prep.preprocessing",
        PreprocessingSettings=lambda **kwargs: kwargs,
        Sample=object,
    )
    stub_module(monkeypatch, "tqdm", tqdm=lambda iterable: iterable)
    stub_module(monkeypatch, "classification.cls_data", make_data=fake_make_data)
    stub_module(monkeypatch, "segmentation.make_dataset", make_segdata=fake_make_segdata)

    module = import_fresh("preprocess.preprocess")
    monkeypatch.setattr(
        module,
        "convert_dataset_unlabeled",
        lambda **kwargs: calls.setdefault("convert_dataset_unlabeled", kwargs),
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "preprocess.py",
            "--workdir",
            str(workdir),
            "--imagesdir",
            str(imagesdir),
            "--labelsdir",
            str(labelsdir),
            "--outputdir",
            str(outputdir),
        ],
    )

    module.main()

    splits_path = workdir / "splits/Task2201_picai_baseline/splits.json"
    assert json.loads(splits_path.read_text()) == {"task": "Task2201_picai_baseline"}
    assert calls["converter_init"]["mha2nnunet_settings"]["preprocessing"] == {
        "matrix_size": [24, 384, 384],
        "spacing": [3.0, 0.5, 0.5],
    }
    assert calls["converter_init"]["output_dir"] == outputdir / "nnUNet_raw_data"
    assert calls["converter_convert"] is True
    assert calls["convert_dataset_unlabeled"]["output_dir"] == outputdir / "nnUNet_test_data"
    assert calls["make_data"]["csv_save_path"] == outputdir / "classification" / "picai_illness_3c.csv"
    assert calls["make_segdata"]["output_dir"] == outputdir / "segmentation" / "segdata"
