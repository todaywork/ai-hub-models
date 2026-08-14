from __future__ import annotations

import hashlib
import json
import shutil
import tempfile
import zipfile
from pathlib import Path

import qai_hub as hub

from qai_hub_models import TargetRuntime
from qai_hub_models.configs.model_metadata import (
    ChipsetAttributes,
    ModelFileMetadata,
    ModelMetadata,
    merge_input_metadata,
)
from qai_hub_models.models.qwen3_0_6b import DEFAULT_PRECISION, MODEL_ID, Model
from qai_hub_models.utils.export.summary import extract_tool_versions

CHECKPOINT = Path("/root/autodl-tmp/qwen3_car_w4a16_cl4096_v17")
OUTPUT_ROOT = Path("/root/autodl-tmp/output/export_sa8775p_multictx_v17")
DOWNLOAD_ROOT = OUTPUT_ROOT / "downloaded_context_bins"
OUTPUT_BASENAME = "qwen3_0_6b-geniex_qairt-w4a16-qualcomm_sa8775p"
OUTPUT_ZIP = OUTPUT_ROOT / f"{OUTPUT_BASENAME}.zip"

SEQUENCE_LENGTHS = [128, 1]
CONTEXT_LENGTHS = [512, 1024, 2048, 4096]

# One successful compile job is sufficient to recover the QAIRT tool versions.
COMPILE_JOB_ID = "jgjq9x8x5"
LINK_JOB_IDS = {
    "part1_of_2": "jpxxqvq3p",
    "part2_of_2": "jpymlel8p",
}


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def get_successful_link_jobs() -> dict[str, hub.LinkJob]:
    jobs: dict[str, hub.LinkJob] = {}
    for component_name, job_id in LINK_JOB_IDS.items():
        job = hub.get_job(job_id)
        status = job.wait()
        if not status.success:
            raise RuntimeError(
                f"Existing link job is not successful: {component_name} "
                f"{job.url} {status}"
            )
        jobs[component_name] = job
    return jobs


def download_context_binaries(
    link_jobs: dict[str, hub.LinkJob],
) -> tuple[dict[str, hub.Model], dict[str, Path]]:
    DOWNLOAD_ROOT.mkdir(parents=True, exist_ok=True)
    target_models: dict[str, hub.Model] = {}
    binary_paths: dict[str, Path] = {}

    for component_name, job in link_jobs.items():
        target_model = job.get_target_model()
        if target_model is None:
            raise RuntimeError(f"Link job has no target model: {job.url}")
        target_models[component_name] = target_model

        expected_path = DOWNLOAD_ROOT / f"{component_name}.bin"
        if expected_path.is_file() and expected_path.stat().st_size > 0:
            print(f"Reusing downloaded binary: {expected_path}")
            downloaded_path = expected_path
        else:
            print(f"Downloading {component_name} from {job.url}")
            downloaded_path = Path(
                target_model.download(str(DOWNLOAD_ROOT / component_name))
            )
            if downloaded_path.resolve() != expected_path.resolve():
                raise RuntimeError(
                    f"Unexpected downloaded path: {downloaded_path}; "
                    f"expected {expected_path}"
                )

        binary_paths[component_name] = downloaded_path
        print(
            f"Downloaded {component_name}: {downloaded_path} "
            f"({downloaded_path.stat().st_size} bytes)"
        )

    manifest = {
        "compile_job_id": COMPILE_JOB_ID,
        "link_jobs": LINK_JOB_IDS,
        "sequence_lengths": SEQUENCE_LENGTHS,
        "context_lengths": CONTEXT_LENGTHS,
        "files": {
            name: {
                "path": str(path),
                "size": path.stat().st_size,
                "sha256": sha256(path),
                "hub_model_id": target_models[name].model_id,
            }
            for name, path in binary_paths.items()
        },
    }
    (DOWNLOAD_ROOT / "download_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    return target_models, binary_paths


def normalize_qairt_input_spec(
    file_metadata: ModelFileMetadata, input_spec: dict
) -> dict:
    """Match ONNX names to the names emitted in QAIRT compiled metadata.

    QAIRT changes '/' and '.' to '_' for the cross-Part embedding tensor. The
    0.59.0 and 0.60.0 exporters sanitize output specs but not graph input specs.
    Exact names remain preferred; only a confirmed compiled-name match is used.
    """
    normalized = {}
    for input_name, spec in input_spec.items():
        metadata_name = input_name
        if metadata_name not in file_metadata.inputs:
            sanitized_name = input_name.replace("/", "_").replace(".", "_")
            if sanitized_name in file_metadata.inputs:
                metadata_name = sanitized_name

        if metadata_name in normalized and metadata_name != input_name:
            raise RuntimeError(
                f"QAIRT input-name normalization collision: {input_name} -> "
                f"{metadata_name}"
            )
        normalized[metadata_name] = spec
    return normalized


def install_local_checkpoint_writer(model: Model) -> None:
    original_writer = model.write_supplementary_files

    def write_supplementary_files_from_local_checkpoint(
        output_dir: str | Path, metadata: ModelMetadata
    ) -> None:
        output_path = Path(output_dir)
        for filename in ("tokenizer.json", "tokenizer_config.json", "config.json"):
            source = CHECKPOINT / filename
            if not source.is_file():
                raise FileNotFoundError(source)
            shutil.copy2(source, output_path / filename)

        chat_template_path = CHECKPOINT / "chat_template.jinja"
        if not chat_template_path.is_file():
            raise FileNotFoundError(chat_template_path)
        tokenizer_config_path = output_path / "tokenizer_config.json"
        tokenizer_config = json.loads(tokenizer_config_path.read_text(encoding="utf-8"))
        tokenizer_config["chat_template"] = chat_template_path.read_text(
            encoding="utf-8"
        )
        tokenizer_config_path.write_text(
            json.dumps(tokenizer_config, ensure_ascii=False, indent=2) + "\n",
            encoding="utf-8",
        )
        return original_writer(output_path, metadata)

    model.write_supplementary_files = write_supplementary_files_from_local_checkpoint


def assemble_bundle(
    link_jobs: dict[str, hub.LinkJob],
    target_models: dict[str, hub.Model],
    binary_paths: dict[str, Path],
) -> Path:
    if OUTPUT_ZIP.exists():
        raise FileExistsError(f"Refusing to overwrite existing bundle: {OUTPUT_ZIP}")

    model = Model.from_pretrained(
        checkpoint=str(CHECKPOINT),
        sequence_lengths=SEQUENCE_LENGTHS,
        context_lengths=CONTEXT_LENGTHS,
        _skip_quantsim_creation=True,
    )
    install_local_checkpoint_writer(model)

    compile_job = hub.get_job(COMPILE_JOB_ID)
    tool_versions, _ = extract_tool_versions(None, None, compile_job)
    if tool_versions is None:
        raise RuntimeError("Unable to recover tool versions from compile job")

    all_input_specs = model.get_input_spec()
    file_metadata_by_name = {}
    for component_name, target_model in target_models.items():
        file_metadata = ModelFileMetadata.from_hub_model(target_model)
        for graph_spec in all_input_specs.by_component(component_name).values():
            normalized_spec = normalize_qairt_input_spec(file_metadata, graph_spec)
            merge_input_metadata(
                file_metadata, normalized_spec, TargetRuntime.GENIEX_QAIRT
            )
        file_metadata_by_name[binary_paths[component_name].name] = file_metadata

    model_metadata = ModelMetadata(
        model_id=MODEL_ID,
        model_name="Qwen3-0.6B",
        runtime=TargetRuntime.GENIEX_QAIRT,
        precision=DEFAULT_PRECISION,
        tool_versions=tool_versions,
        model_files=file_metadata_by_name,
        chipset_attributes=ChipsetAttributes.from_hub_device(
            link_jobs["part1_of_2"].device
        ),
    )

    OUTPUT_ROOT.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(
        prefix="bundle_build_", dir=OUTPUT_ROOT
    ) as temp_dir:
        bundle_dir = Path(temp_dir) / OUTPUT_BASENAME
        bundle_dir.mkdir()
        for component_name, source_path in binary_paths.items():
            shutil.copy2(source_path, bundle_dir / f"{component_name}.bin")

        model.write_supplementary_files(bundle_dir, model_metadata)
        model_metadata.to_json(bundle_dir / "metadata.json")

        archive_base = OUTPUT_ROOT / OUTPUT_BASENAME
        return Path(
            shutil.make_archive(
                str(archive_base),
                "zip",
                root_dir=temp_dir,
                base_dir=OUTPUT_BASENAME,
            )
        )


def verify_bundle(bundle_path: Path) -> None:
    prefix = f"{OUTPUT_BASENAME}/"
    required = {
        prefix + "part1_of_2.bin",
        prefix + "part2_of_2.bin",
        prefix + "metadata.json",
        prefix + "genie_config.json",
        prefix + "tokenizer.json",
        prefix + "tokenizer_config.json",
        prefix + "config.json",
    }
    with zipfile.ZipFile(bundle_path) as archive:
        names = set(archive.namelist())
        missing = required - names
        if missing:
            raise RuntimeError(f"Bundle is missing required files: {sorted(missing)}")
        metadata = json.loads(archive.read(prefix + "metadata.json"))
        genie_config = json.loads(archive.read(prefix + "genie_config.json"))

    if set(metadata["model_files"]) != {"part1_of_2.bin", "part2_of_2.bin"}:
        raise RuntimeError(
            f"Unexpected model files in metadata: {list(metadata['model_files'])}"
        )
    if 4096 not in metadata["genie"]["context_lengths"]:
        raise RuntimeError(
            f"Unexpected context lengths: {metadata['genie']['context_lengths']}"
        )

    print(f"Verified Genie config keys: {sorted(genie_config)}")
    print(f"BUNDLE_PATH={bundle_path}")
    print(f"BUNDLE_SIZE={bundle_path.stat().st_size}")
    print(f"BUNDLE_SHA256={sha256(bundle_path)}")


def main() -> None:
    for required_path in (
        CHECKPOINT / "model.encodings",
        CHECKPOINT / "tokenizer.json",
        CHECKPOINT / "tokenizer_config.json",
        CHECKPOINT / "config.json",
        CHECKPOINT / "chat_template.jinja",
    ):
        if not required_path.is_file():
            raise FileNotFoundError(required_path)

    link_jobs = get_successful_link_jobs()
    target_models, binary_paths = download_context_binaries(link_jobs)
    bundle_path = assemble_bundle(link_jobs, target_models, binary_paths)
    verify_bundle(bundle_path)


if __name__ == "__main__":
    main()
