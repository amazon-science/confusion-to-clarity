"""Shared fixtures for tests."""

import csv
import json

import numpy as np
import pytest

from src.data_loader import Dataset, Label, Sample


@pytest.fixture
def hierarchical_labels():
    """6 labels, 2 levels (domain > task)."""
    return [
        Label(
            name="Billing__Refund",
            levels=["Billing", "Refund"],
            description="Customer wants a refund on a charge",
        ),
        Label(
            name="Billing__Invoice",
            levels=["Billing", "Invoice"],
            description="Customer has questions about their invoice",
        ),
        Label(
            name="Billing__Other",
            levels=["Billing", "Other"],
            description="General billing questions",
        ),
        Label(
            name="Shipping__Track",
            levels=["Shipping", "Track"],
            description="Customer wants to track their package",
        ),
        Label(
            name="Shipping__Delay",
            levels=["Shipping", "Delay"],
            description="Customer reports a shipping delay",
        ),
        Label(
            name="Shipping__Return",
            levels=["Shipping", "Return"],
            description="Customer wants to return a shipped item",
        ),
    ]


@pytest.fixture
def hierarchical_dataset(hierarchical_labels):
    """Hierarchical dataset with 6 samples."""
    samples = [
        Sample(id="1", query="I want my money back for order #123", label="Billing__Refund"),
        Sample(id="2", query="Can you send me a copy of my invoice?", label="Billing__Invoice"),
        Sample(id="3", query="I have a question about my billing account", label="Billing__Other"),
        Sample(id="4", query="Where is my package right now?", label="Shipping__Track"),
        Sample(
            id="5", query="My order hasn't arrived and it's been 2 weeks", label="Shipping__Delay"
        ),
        Sample(id="6", query="I want to send this item back", label="Shipping__Return"),
    ]
    return Dataset(name="test_hierarchical", labels=hierarchical_labels, samples=samples)


@pytest.fixture
def dataset_dir(hierarchical_labels, tmp_path):
    """Write a full dataset to disk in standard format."""
    labels_data = {
        "embedding_model": "test-model",
        "labels": [
            {
                "name": l.name,
                "levels": l.levels,
                "description": l.description,
                "embedding": (np.random.default_rng(i).standard_normal(64) / 8).tolist(),
            }
            for i, l in enumerate(hierarchical_labels)
        ],
        "special_labels": {},
    }

    with open(tmp_path / "labels.json", "w") as f:
        json.dump(labels_data, f)

    with open(tmp_path / "test.csv", "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["id", "query", "label", "language"])
        writer.writerow(["1", "I want my money back", "Billing__Refund", "en"])
        writer.writerow(["2", "Send me the invoice", "Billing__Invoice", "en"])
        writer.writerow(["3", "Track my package", "Shipping__Track", "en"])
        writer.writerow(["4", "Package is late", "Shipping__Delay", "en"])

    return tmp_path


@pytest.fixture
def sample_knowledge():
    """Sample merged knowledge for testing injector."""
    return {
        "Billing__Refund <> Billing__Invoice": {
            "label_a": "Billing__Refund",
            "label_b": "Billing__Invoice",
            "boundary": "Classify as 'Billing__Refund' when the customer explicitly requests money back. Classify as 'Billing__Invoice' when they ask to view or receive a copy of billing documents.",
        },
        "Shipping__Track <> Shipping__Delay": {
            "label_a": "Shipping__Track",
            "label_b": "Shipping__Delay",
            "boundary": "Classify as 'Shipping__Track' when the customer wants current location info. Classify as 'Shipping__Delay' when they report the package is overdue or late.",
        },
    }


@pytest.fixture
def sample_partner_lookup():
    """Sample partner lookup for testing augmenter."""
    return {
        "Billing__Refund": [
            {"partner": "Billing__Invoice", "as_gt": 10, "as_pred": 5, "total": 15},
            {"partner": "Billing__Other", "as_gt": 3, "as_pred": 2, "total": 5},
        ],
        "Billing__Invoice": [
            {"partner": "Billing__Refund", "as_gt": 5, "as_pred": 10, "total": 15},
        ],
        "Shipping__Track": [
            {"partner": "Shipping__Delay", "as_gt": 8, "as_pred": 4, "total": 12},
        ],
        "Shipping__Delay": [
            {"partner": "Shipping__Track", "as_gt": 4, "as_pred": 8, "total": 12},
            {"partner": "Shipping__Return", "as_gt": 2, "as_pred": 1, "total": 3},
        ],
    }
