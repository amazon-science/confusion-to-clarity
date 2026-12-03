"""Tests for dataset conversion and preprocessing output structure.

Tests the offline parts of preprocessing (no Bedrock calls needed).
Verifies file creation, format correctness, and reproducibility.
"""

import csv
import json

import pytest

from scripts.convert_dataset import (
    CONVERTERS,
)


@pytest.fixture
def mock_wos_raw(tmp_path):
    """Create minimal WOS-like raw data for testing conversion."""
    raw_dir = tmp_path / "raw"
    raw_dir.mkdir()

    abstracts = [
        "Neural networks for image recognition tasks in computer vision.",
        "Deep learning applied to natural language processing problems.",
        "Cardiovascular disease risk factors in elderly populations.",
        "Alzheimer's biomarkers detected via PET imaging scans.",
        "Finite element analysis for structural beam design.",
        "Hydraulic systems in modern manufacturing plants.",
    ]
    # 5 abstracts per label (30 samples), so val/test are non-empty after the split
    (raw_dir / "X.txt").write_text(
        "\n".join(f"{a} (variant {k})" for k in range(5) for a in abstracts)
    )
    (raw_dir / "Y.txt").write_text("\n".join(str(i) for _ in range(5) for i in range(6)))

    # Real xlsx with the WOS metadata columns the converter reads
    import openpyxl

    wb = openpyxl.Workbook()
    ws = wb.active
    ws.append(["Y1", "Y2", "Y", "Domain", "area", "keywords"])
    ws.append([0, 0, 0, "CS", "Computer vision", ""])
    ws.append([0, 1, 1, "CS", "NLP", ""])
    ws.append([1, 0, 2, "Medical", "Cardiology", ""])
    ws.append([1, 1, 3, "Medical", "Alzheimer's Disease", ""])
    ws.append([2, 0, 4, "MAE", "Structural analysis", ""])
    ws.append([2, 1, 5, "MAE", "Hydraulics", ""])
    meta_dir = raw_dir / "Meta-data"
    meta_dir.mkdir()
    wb.save(meta_dir / "Data.xlsx")

    return raw_dir


class TestConvertDataset:
    def test_creates_expected_files(self, mock_wos_raw, tmp_path):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(
            {
                "name": "wos",
                "raw_dir": str(mock_wos_raw),
                "output_dir": str(tmp_path / "output"),
                "source": "test",
                "num_levels": 2,
                "split": {"train": 0.5, "val": 0.17, "test": 0.33, "seed": 42},
            }
        )

        CONVERTERS["wos"](cfg, mock_wos_raw.parent)

        output_dir = tmp_path / "output"
        assert (output_dir / "labels.json").exists()
        assert (output_dir / "train.csv").exists()
        assert (output_dir / "val.csv").exists()
        assert (output_dir / "test.csv").exists()
        assert (output_dir / "metadata.json").exists()

    def test_labels_structure(self, mock_wos_raw, tmp_path):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(
            {
                "name": "wos",
                "raw_dir": str(mock_wos_raw),
                "output_dir": str(tmp_path / "output"),
                "source": "test",
                "num_levels": 2,
                "split": {"train": 0.5, "val": 0.17, "test": 0.33, "seed": 42},
            }
        )

        CONVERTERS["wos"](cfg, mock_wos_raw.parent)

        with open(tmp_path / "output" / "labels.json") as f:
            data = json.load(f)

        assert len(data["labels"]) == 6
        for label in data["labels"]:
            assert "name" in label
            assert "levels" in label
            assert len(label["levels"]) == 2
            assert "__" in label["name"]
            assert "id" not in label

    def test_no_sample_loss(self, mock_wos_raw, tmp_path):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(
            {
                "name": "wos",
                "raw_dir": str(mock_wos_raw),
                "output_dir": str(tmp_path / "output"),
                "source": "test",
                "num_levels": 2,
                "split": {"train": 0.5, "val": 0.17, "test": 0.33, "seed": 42},
            }
        )

        CONVERTERS["wos"](cfg, mock_wos_raw.parent)

        output_dir = tmp_path / "output"
        total = 0
        for split in ["train", "val", "test"]:
            with open(output_dir / f"{split}.csv") as f:
                reader = csv.DictReader(f)
                rows = list(reader)
                total += len(rows)
                for row in rows:
                    assert "id" in row
                    assert "query" in row
                    assert "label" in row

        assert total == 30

    def test_reproducibility(self, mock_wos_raw, tmp_path):
        from omegaconf import OmegaConf

        outputs = []
        for i in range(10):
            out_dir = tmp_path / f"run_{i}"
            cfg = OmegaConf.create(
                {
                    "name": "wos",
                    "raw_dir": str(mock_wos_raw),
                    "output_dir": str(out_dir),
                    "source": "test",
                    "num_levels": 2,
                    "split": {"train": 0.5, "val": 0.17, "test": 0.33, "seed": 42},
                }
            )
            CONVERTERS["wos"](cfg, mock_wos_raw.parent)
            outputs.append(out_dir)

        # All 10 runs produce identical files
        for split in ["train.csv", "val.csv", "test.csv", "labels.json", "metadata.json"]:
            content_0 = (outputs[0] / split).read_text()
            for other in outputs[1:]:
                assert (other / split).read_text() == content_0, f"{split} differs between runs"

    def test_different_seed_different_split(self, mock_wos_raw, tmp_path):
        from omegaconf import OmegaConf

        results = []
        for seed in [42, 123]:
            out_dir = tmp_path / f"seed_{seed}"
            cfg = OmegaConf.create(
                {
                    "name": "wos",
                    "raw_dir": str(mock_wos_raw),
                    "output_dir": str(out_dir),
                    "source": "test",
                    "num_levels": 2,
                    "split": {"train": 0.5, "val": 0.17, "test": 0.33, "seed": seed},
                }
            )
            CONVERTERS["wos"](cfg, mock_wos_raw.parent)
            results.append(
                {
                    split: {r["id"] for r in csv.DictReader(open(out_dir / f"{split}.csv"))}
                    for split in ("train", "val", "test")
                }
            )

        # Different seeds assign different samples to the splits; nothing is lost
        assert results[0]["test"]
        assert results[0] != results[1]
        for r in results:
            assert len(r["train"] | r["val"] | r["test"]) == 30

    def test_metadata_structure(self, mock_wos_raw, tmp_path):
        from omegaconf import OmegaConf

        cfg = OmegaConf.create(
            {
                "name": "wos",
                "raw_dir": str(mock_wos_raw),
                "output_dir": str(tmp_path / "output"),
                "source": "test",
                "num_levels": 2,
                "split": {"train": 0.5, "val": 0.17, "test": 0.33, "seed": 42},
            }
        )

        CONVERTERS["wos"](cfg, mock_wos_raw.parent)

        with open(tmp_path / "output" / "metadata.json") as f:
            meta = json.load(f)

        assert meta["num_levels"] == 2
        assert meta["num_labels"] == 6
        assert "levels_summary" in meta
        assert meta["levels_summary"]["L1_classes"] == 3
        assert meta["levels_summary"]["L2_classes"] == 6
        assert meta["splits"]["total"] == 30
        assert "label_counts" in meta
