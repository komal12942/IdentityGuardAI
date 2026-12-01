"""Tests for the read-only synthetic sample-document endpoints."""

from io import BytesIO

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from PIL import Image

from app.routes.samples import MANIFEST_PATH, router


@pytest.fixture()
def client():
    app = FastAPI()
    app.include_router(router)

    return TestClient(app)


def test_manifest_exists_in_repository():
    assert MANIFEST_PATH.is_file(), (
        "sample_documents/samples.json is missing - run "
        "backend/scripts/make_sample_documents.py"
    )


def test_lists_samples_with_provenance_and_no_labels(client):
    response = client.get("/api/v1/samples")

    assert response.status_code == 200

    body = response.json()

    assert body["count"] >= 1
    assert body["labels"] == "none"
    assert "not real identity documents" in body["disclaimer"].lower()

    for sample in body["samples"]:
        assert sample["labels"] is None
        assert sample["url"] == f"/api/v1/samples/{sample['file']}"
        assert sample["category"] in {"clean", "manipulated", "challenging"}
        assert sample["provenance"] is None  # not set in the manifest


def test_serves_a_listed_sample_image(client):
    sample = client.get("/api/v1/samples").json()["samples"][0]

    response = client.get(sample["url"])

    assert response.status_code == 200
    assert response.headers["content-type"].startswith("image/")
    assert response.content[:2] == b"\xff\xd8"  # JPEG magic

    # Browsers only render the gallery <img> when the response is inline, and
    # nosniff keeps a mismatched media type from being treated as a download.
    assert response.headers["content-disposition"].startswith("inline")
    assert response.headers["x-content-type-options"] == "nosniff"

    # The bytes are a decodable image, not an HTML error page with a JPEG name.
    with Image.open(BytesIO(response.content)) as image:
        assert image.size[0] > 0 and image.size[1] > 0


def test_unknown_sample_is_404(client):
    assert client.get("/api/v1/samples/does_not_exist.jpg").status_code == 404


def test_manifest_itself_is_not_served(client):
    assert client.get("/api/v1/samples/samples.json").status_code == 404


def test_path_traversal_is_rejected(client):
    assert client.get("/api/v1/samples/..%2F..%2Fbackend%2Fapp%2Fmain.py").status_code == 404
    assert client.get("/api/v1/samples/%2e%2e%2f%2e%2e%2fREADME.md").status_code == 404
