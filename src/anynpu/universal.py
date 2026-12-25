"""Universal model interface: ONNX, Hugging Face, TorchScript and scikit-learn.

``AutoModel`` is a single entry point for inference across model families:

* **ONNX** files and AnyNPU ONNX bundles run through :class:`anynpu.driver.NPUDriver`
  (NPU selection, fallback, tuning-cache preference, caches).
* **Hugging Face Transformers** models (local directories or Hub IDs) run through
  ``transformers.pipeline`` on the best PyTorch accelerator AnyNPU can find.
* **TorchScript** files run on the best PyTorch accelerator.
* **scikit-learn / joblib** models run on CPU.

The regular NPU-specific commands (``run``/``bench``/``tune``/``serve``/
``prepare``) remain ONNX-first; use ``anynpu infer`` or ``AutoModel`` for the
universal path, and ``anynpu import`` to convert models to ONNX bundles when
you want full NPU execution-provider support.
"""

from __future__ import annotations

import ast
import json
import os
import re
from pathlib import Path
from typing import Any, Dict, List, Mapping, Optional, Tuple

import numpy as np

from .bundle import bundle_local_file, read_manifest
from .errors import ModelError, UniversalModelError
from .utils import truncate

_PIPELINE_TASK_BY_ARCH = (
    ("ForSequenceClassification", "text-classification"),
    ("ForTokenClassification", "token-classification"),
    ("ForQuestionAnswering", "question-answering"),
    ("ForMaskedLM", "fill-mask"),
    ("ForCausalLM", "text-generation"),
    ("ForSeq2SeqLM", "text2text-generation"),
    ("ForConditionalGeneration", "text2text-generation"),
    ("ForImageClassification", "image-classification"),
    ("ForObjectDetection", "object-detection"),
    ("ForImageSegmentation", "image-segmentation"),
    ("ForAudioClassification", "audio-classification"),
    ("ForCTC", "automatic-speech-recognition"),
    ("ForSpeechSeq2Seq", "automatic-speech-recognition"),
    ("ForFeatureExtraction", "feature-extraction"),
    ("ForSequenceEmbedding", "feature-extraction"),
)

_HF_REPO_RE = re.compile(r"^[A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+$")


def _array_to_wire(array: np.ndarray) -> Any:
    arr = np.asarray(array)
    if arr.dtype == object:
        return arr.astype(str).tolist()
    if arr.dtype.name == "bfloat16":
        return arr.astype(np.float32).tolist()
    return arr.tolist()


def to_jsonable(value: Any) -> Any:
    """Recursively convert NumPy, torch, pipeline outputs into JSON-safe values."""
    if value is None or isinstance(value, (str, int, float, bool)):
        return value
    if isinstance(value, np.ndarray):
        return _array_to_wire(value)
    if isinstance(value, np.generic):
        return value.item()
    if isinstance(value, Mapping):
        return {str(key): to_jsonable(item) for key, item in value.items()}
    if isinstance(value, (list, tuple, set)):
        return [to_jsonable(item) for item in value]
    # torch.Tensor (without importing torch eagerly)
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "tolist"):
        try:
            return to_jsonable(value.detach().cpu().tolist())
        except Exception:
            pass
    return str(value)


def parse_numeric_input(value: Any, dtype: Any = None) -> np.ndarray:
    """Parse a CLI/API numeric input: array, literal, comma list, or @file."""
    if isinstance(value, np.ndarray):
        array = value
    elif isinstance(value, (list, tuple, int, float, bool)):
        array = np.asarray(value)
    elif isinstance(value, str):
        text = value.strip()
        path: Optional[Path] = None
        if text.startswith("@"):
            path = Path(text[1:]).expanduser()
        elif text and os.path.isfile(os.path.expanduser(text)):
            path = Path(text).expanduser()
        if path is not None:
            if not path.is_file():
                raise ModelError(f"Input file not found: {path}")
            suffix = path.suffix.lower()
            if suffix == ".npy":
                array = np.load(str(path), allow_pickle=False)
            elif suffix == ".csv":
                array = np.loadtxt(str(path), delimiter=",")
            else:
                array = parse_numeric_input(path.read_text(encoding="utf-8"))
        else:
            parsed: Any = None
            try:
                parsed = json.loads(text)
            except ValueError:
                try:
                    parsed = ast.literal_eval(text)
                except (ValueError, SyntaxError):
                    if "," in text or ";" in text:
                        try:
                            parsed = json.loads("[" + text.replace(";", "],[").replace("\n", "],[") + "]")
                        except ValueError:
                            parsed = None
                    if parsed is None:
                        raise ModelError(f"Could not parse numeric input: {value[:80]!r}")
            array = np.asarray(parsed)
    else:
        raise ModelError(f"Unsupported input value type: {type(value).__name__}")
    if dtype is not None:
        array = array.astype(dtype)
    return array


def _looks_like_hf_repo(text: str) -> bool:
    if text.startswith("hf:"):
        return True
    path = Path(text).expanduser()
    if path.exists():
        return False
    return bool(_HF_REPO_RE.match(text))


def _infer_hf_task(source: str) -> Optional[str]:
    """Infer a pipeline task from a local config or the Hugging Face Hub."""
    local = Path(source).expanduser()
    config: Optional[Dict[str, Any]] = None
    if local.is_dir() and (local / "config.json").is_file():
        try:
            config = json.loads((local / "config.json").read_text(encoding="utf-8"))
        except (OSError, ValueError):
            config = None
    if config is None:
        try:
            from huggingface_hub import hf_hub_download  # type: ignore

            config_path = hf_hub_download(repo_id=source, filename="config.json")
            config = json.loads(Path(config_path).read_text(encoding="utf-8"))
        except Exception:
            config = None
    if not isinstance(config, dict):
        return None
    tag = config.get("pipeline_tag")
    if isinstance(tag, str) and tag:
        return tag
    for architecture in config.get("architectures") or []:
        for marker, task in _PIPELINE_TASK_BY_ARCH:
            if marker in str(architecture):
                return task
    return None


class AutoModel:
    """One inference interface for ONNX, Hugging Face, TorchScript and sklearn."""

    def __init__(self) -> None:  # use AutoModel.load(...)
        raise TypeError("Use AutoModel.load(source, ...) to create a model.")

    # -- loading -----------------------------------------------------------
    @classmethod
    def load(
        cls,
        source: Any,
        *,
        task: Optional[str] = None,
        device: Optional[str] = None,
        provider: Optional[str] = None,
        mode: str = "latency",
        cache_dir: Optional[Any] = None,
        provider_options: Optional[Dict[str, Any]] = None,
        strict_npu: bool = False,
        low_memory: bool = False,
        stage_mb: float = 64.0,
        memory_budget_mb: Optional[float] = None,
        max_loaded_stages: Optional[int] = None,
    ) -> "AutoModel":
        """Load any supported model: ONNX/bundle, HF pipeline, TorchScript, sklearn.

        ``low_memory=True`` stages ONNX models on disk and loads one part at a
        time into RAM (see :mod:`anynpu.lowram`); for joblib/sklearn models it
        memory-maps array data when possible.
        """
        if not isinstance(source, (str, os.PathLike)):
            raise ModelError("source must be a file path, directory, bundle, or Hugging Face repo id")
        raw = str(source)
        path = Path(raw).expanduser()
        manifest = read_manifest(path) if path.is_dir() else None
        from .lowram import is_lowram_plan

        plan_dir = path.is_dir() and is_lowram_plan(path)
        bundle_name: Optional[str] = None
        if manifest is not None:
            bundle_name = str(manifest.get("name") or path.name)
            framework = str(manifest.get("framework"))
            if task is None and isinstance(manifest.get("task"), str):
                task = manifest["task"]
            if framework == "onnx":
                resolved_source: Any = bundle_local_file(path, manifest)
            elif framework in ("torchscript", "sklearn"):
                resolved_source = bundle_local_file(path, manifest)
            else:  # hf
                rel = str(manifest.get("model") or "")
                local_dir = (path / rel).resolve() if rel else path
                if rel and local_dir.is_dir():
                    resolved_source = local_dir
                else:
                    resolved_source = rel or raw
        elif plan_dir:
            framework = "onnx"
            resolved_source = raw
            bundle_name = path.name
        else:
            framework = cls._detect_framework(raw)
            resolved_source = raw

        model = cls.__new__(cls)
        model.source = raw
        model.framework = framework
        model.name = bundle_name or (Path(str(resolved_source)).stem if isinstance(resolved_source, (str, os.PathLike)) and Path(str(resolved_source)).is_file() else str(resolved_source))
        model.task = task
        model.bundle_dir = path if manifest is not None else None
        if framework == "onnx":
            model._init_onnx(
                resolved_source,
                provider=provider,
                mode=mode,
                cache_dir=cache_dir,
                provider_options=provider_options,
                strict_npu=strict_npu,
                low_memory=low_memory,
                stage_mb=stage_mb,
                memory_budget_mb=memory_budget_mb,
                max_loaded_stages=max_loaded_stages,
            )
        elif framework == "hf":
            hf_source = str(resolved_source)
            if hf_source.startswith("hf:"):
                hf_source = hf_source[3:]
            model._init_hf(hf_source, task=task, device=device)
        elif framework == "torchscript":
            model._init_torchscript(str(resolved_source), device=device)
        elif framework == "sklearn":
            model._init_sklearn(str(resolved_source), low_memory=low_memory)
        else:  # pragma: no cover - guarded by bundle/read_manifest/detect
            raise ModelError(f"Unsupported model framework {framework!r}")
        return model

    @staticmethod
    def _detect_framework(raw: str) -> str:
        if raw.startswith("hf:"):
            return "hf"
        path = Path(raw).expanduser()
        if path.is_file():
            suffix = path.suffix.lower()
            if suffix == ".onnx":
                return "onnx"
            if suffix in (".pt", ".pth", ".torchscript"):
                return "torchscript"
            if suffix in (".joblib", ".pkl"):
                return "sklearn"
            raise ModelError(
                f"Unsupported model file type {suffix!r}. Supported: .onnx, .pt/.pth/.torchscript, "
                ".joblib/.pkl, Hugging Face model directories, or Hugging Face repo ids (org/name or hf:org/name)."
            )
        if path.is_dir():
            if (path / "config.json").is_file() and (
                (path / "model.safetensors").is_file()
                or (path / "pytorch_model.bin").is_file()
                or (path / "model.safetensors.index.json").is_file()
                or (path / "pytorch_model.bin.index.json").is_file()
            ):
                return "hf"
            for candidate in ("onnx/model.onnx", "model.onnx"):
                if (path / candidate).is_file():
                    return "onnx"
            onnx_files = sorted(path.glob("*.onnx"))
            if len(onnx_files) == 1:
                return "onnx"
            if (path / "config.json").is_file():
                return "hf"
            raise ModelError(
                f"Directory {path} is not a recognised model: expected an AnyNPU bundle (anynpu.json), "
                "a Hugging Face model directory (config.json + weights), or an ONNX file."
            )
        if _looks_like_hf_repo(raw):
            return "hf"
        raise ModelError(f"Model source not found: {raw}")

    # -- ONNX --------------------------------------------------------------
    def _init_onnx(
        self,
        model_path: Any,
        *,
        provider: Optional[str],
        mode: str,
        cache_dir: Optional[Any],
        provider_options: Optional[Dict[str, Any]],
        strict_npu: bool,
        low_memory: bool = False,
        stage_mb: float = 64.0,
        memory_budget_mb: Optional[float] = None,
        max_loaded_stages: Optional[int] = None,
    ) -> None:
        from .driver import NPUDriver
        from .feeds import describe_inputs, describe_outputs

        self._driver = NPUDriver()
        cache = Path(cache_dir).expanduser() if cache_dir else None
        self._bundle = self._driver.create_session(
            str(model_path),
            provider=provider,
            mode=mode,
            cache_dir=cache,
            provider_options=provider_options,
            strict_npu=strict_npu,
            low_memory=low_memory,
            stage_mb=stage_mb,
            memory_budget_mb=memory_budget_mb,
            max_loaded_stages=max_loaded_stages,
        )
        self._input_names = [meta.name for meta in self._bundle.inputs]
        self._output_names = [meta.name for meta in self._bundle.outputs]
        self._inputs_meta = describe_inputs(self._bundle)
        self._outputs_meta = describe_outputs(self._bundle)
        self.provider = {
            "id": self._bundle.provider_id,
            "name": self._bundle.provider_name,
            "tier": self._bundle.tier,
            "ep_name": self._bundle.ep_name,
            "ep_used": list(self._bundle.ep_used),
            "mode": self._bundle.mode,
        }

    def _onnx_feeds(
        self, values: Optional[Mapping[str, Any]], seed: int = 0, batch_size: Optional[int] = None
    ) -> Tuple[Dict[str, np.ndarray], List[str]]:
        from .feeds import build_feeds_from_values

        try:
            return build_feeds_from_values(
                self._bundle,
                dict(values or {}),
                seed=int(seed),
                batch_size=batch_size,
                fill_random=True,
            )
        except ModelError:
            raise
        except Exception as exc:
            raise UniversalModelError(f"Could not build ONNX inputs: {truncate(str(exc), 300)}") from exc

    def _onnx_predict(
        self, values: Optional[Mapping[str, Any]], seed: int = 0, batch_size: Optional[int] = None
    ) -> Tuple[Dict[str, np.ndarray], List[str]]:
        feeds, random_names = self._onnx_feeds(values, seed=seed, batch_size=batch_size)
        try:
            outputs = self._bundle.run(feeds)
        except Exception as exc:
            raise UniversalModelError(
                f"ONNX inference failed on {self._bundle.provider_id}: {truncate(str(exc), 400)}"
            ) from exc
        result: Dict[str, np.ndarray] = {}
        for index, value in enumerate(outputs):
            name = self._output_names[index] if index < len(self._output_names) else f"output_{index}"
            result[name] = np.asarray(value)
        return result, random_names

    # -- Hugging Face ------------------------------------------------------
    def _init_hf(self, source: str, *, task: Optional[str], device: Optional[str]) -> None:
        try:
            import torch  # type: ignore
            import transformers  # type: ignore
        except ImportError as exc:
            raise UniversalModelError(
                'Hugging Face models need transformers and PyTorch. Install with: pip install "anynpu[hf]" '
                "(or pip install transformers torch)."
            ) from exc
        from .training import select_training_device

        selected = select_training_device(requested=device, torch_module=torch)
        device_obj = torch.device(selected.id)
        if selected.id == "cpu":
            device_arg: Any = -1
        elif selected.id.startswith("cuda"):
            device_arg = int(device_obj.index or 0)
        else:
            device_arg = device_obj
        resolved_task = task
        if resolved_task is None:
            resolved_task = _infer_hf_task(source)
        try:
            if resolved_task is not None:
                pipe = transformers.pipeline(task=resolved_task, model=source, device=device_arg)
            else:
                # Let transformers infer the task (works with Hub access/cache).
                pipe = transformers.pipeline(task=None, model=source, device=device_arg)
        except Exception as exc:
            hint = ""
            if resolved_task is None:
                hint = " Pass --task (for example --task text-classification) if the task cannot be inferred."
            raise UniversalModelError(
                f"Could not load Hugging Face pipeline for {source!r}: {truncate(str(exc), 500)}.{hint}"
            ) from exc
        self._pipeline = pipe
        self._hf_torch = torch
        self._device_id = selected.id
        self._device_name = selected.name
        self._device_backend = selected.backend
        self._hf_device_kind = selected.kind
        self.task = getattr(pipe, "task", resolved_task)
        self._transformer_version = getattr(transformers, "__version__", "unknown")

    # -- TorchScript -------------------------------------------------------
    def _init_torchscript(self, path: str, *, device: Optional[str]) -> None:
        try:
            import torch  # type: ignore
        except ImportError as exc:
            raise UniversalModelError(
                'TorchScript models need PyTorch. Install with: pip install "anynpu[train]" (or pip install torch).'
            ) from exc
        from .training import select_training_device

        if not Path(path).expanduser().is_file():
            raise ModelError(f"TorchScript model not found: {path}")
        selected = select_training_device(requested=device, torch_module=torch)
        device_obj = torch.device(selected.id)
        try:
            module = torch.jit.load(path, map_location="cpu")
            module = module.to(device_obj)
            module.eval()
        except Exception as exc:
            raise UniversalModelError(
                f"Could not load TorchScript model {path!r}: {truncate(str(exc), 400)}"
            ) from exc
        schema = getattr(module, "forward", None)
        schema = getattr(schema, "schema", None)
        arguments: List[Dict[str, Any]] = []
        if schema is not None:
            for arg in list(schema.arguments)[1:]:
                arguments.append({"name": str(arg.name), "type": str(arg.type)})
        self._ts_module = module
        self._ts_torch = torch
        self._ts_device = device_obj
        self._device_id = selected.id
        self._device_name = selected.name
        self._device_backend = selected.backend
        self.input_names = [arg["name"] for arg in arguments]
        self._ts_arguments = arguments

    # -- scikit-learn ------------------------------------------------------
    def _init_sklearn(self, path: str, *, low_memory: bool = False) -> None:
        try:
            import joblib  # type: ignore
        except ImportError as exc:
            raise UniversalModelError(
                'scikit-learn models need joblib. Install with: pip install "anynpu[sklearn]" '
                "(or pip install joblib scikit-learn)."
            ) from exc
        if not Path(path).expanduser().is_file():
            raise ModelError(f"Model file not found: {path}")
        try:
            if low_memory:
                try:
                    estimator = joblib.load(path, mmap_mode="r")
                except Exception:
                    estimator = joblib.load(path)
            else:
                estimator = joblib.load(path)
        except Exception as exc:
            raise UniversalModelError(
                f"Could not load scikit-learn/joblib model {path!r}: {truncate(str(exc), 400)}"
            ) from exc
        if not hasattr(estimator, "predict"):
            raise UniversalModelError(
                f"Loaded object {type(estimator).__name__} from {path!r} has no predict() method."
            )
        self._sk_estimator = estimator
        self._device_id = "cpu"
        self._device_name = "CPU (scikit-learn)"
        self._device_backend = "sklearn"
        self._sk_class = f"{type(estimator).__module__}.{type(estimator).__name__}"
        self._sk_n_features = getattr(estimator, "n_features_in_", None)

    # -- introspection -----------------------------------------------------
    def describe(self) -> Dict[str, Any]:
        info: Dict[str, Any] = {
            "name": self.name,
            "source": self.source,
            "framework": self.framework,
            "task": self.task,
        }
        if self.framework == "onnx":
            info.update(
                {
                    "device": f"{self._bundle.provider_id} ({self._bundle.tier})",
                    "provider": self.provider,
                    "mode": self._bundle.session_mode,
                    "inputs": self._inputs_meta,
                    "outputs": self._outputs_meta,
                    "cache_retry": self._bundle.cache_retry,
                }
            )
            if getattr(self._bundle.session, "is_lowram", False):
                info["low_memory"] = self._bundle.session.stats()
        elif self.framework == "hf":
            info.update(
                {
                    "device": self._device_id,
                    "device_name": self._device_name,
                    "backend": self._device_backend,
                    "pipeline": type(self._pipeline).__name__,
                    "transformers_version": self._transformer_version,
                }
            )
        elif self.framework == "torchscript":
            info.update(
                {
                    "device": self._device_id,
                    "device_name": self._device_name,
                    "backend": self._device_backend,
                    "inputs": list(self._ts_arguments),
                }
            )
        elif self.framework == "sklearn":
            info.update(
                {
                    "device": self._device_id,
                    "device_name": self._device_name,
                    "backend": self._device_backend,
                    "estimator": self._sk_class,
                    "n_features_in": self._sk_n_features,
                    "has_predict_proba": hasattr(self._sk_estimator, "predict_proba"),
                }
            )
        return info

    # -- inference ---------------------------------------------------------
    def predict(self, *inputs: Any, **kwargs: Any) -> Any:
        """Run inference.

        * ONNX: pass a mapping ``{input_name: values}``, positional arrays in
          model input order, or nothing to fill every input with synthetic
          random tensors. Returns ``{output_name: numpy.ndarray}``.
        * Hugging Face: positional arguments are passed straight to the
          Transformers pipeline (e.g. one text string, a batch list, or
          question + context); returns JSON-friendly pipeline output.
        * TorchScript: pass one numeric array per forward() tensor argument;
          returns NumPy arrays / nested Python values.
        * scikit-learn: pass one 2-D array (or a single 1-D sample); returns
          predictions as Python values. Use ``predict_proba=True`` for
          probabilities when available.
        """
        if self.framework == "onnx":
            values = self._coerce_onnx_inputs(inputs)
            seed = int(kwargs.pop("seed", 0) or 0)
            batch_size = kwargs.pop("batch_size", None)
            outputs, _ = self._onnx_predict(values, seed=seed, batch_size=batch_size)
            return outputs
        if self.framework == "hf":
            if not inputs:
                raise UniversalModelError("This pipeline model needs at least one input.")
            try:
                with self._hf_torch.no_grad():
                    result = self._pipeline(*inputs, **kwargs)
            except Exception as exc:
                raise UniversalModelError(
                    f"Hugging Face pipeline inference failed: {truncate(str(exc), 500)}"
                ) from exc
            return to_jsonable(result)
        if self.framework == "torchscript":
            if not inputs:
                raise UniversalModelError("TorchScript models need tensor inputs.")
            arguments = self._ts_arguments
            if arguments and len(inputs) != len(arguments):
                names = ", ".join(arg["name"] for arg in arguments)
                raise UniversalModelError(
                    f"TorchScript forward() expects {len(arguments)} tensor argument(s) ({names}); got {len(inputs)}."
                )
            tensors = [self._to_torch_tensor(value) for value in inputs]
            try:
                with self._ts_torch.no_grad():
                    result = self._ts_module(*tensors)
            except Exception as exc:
                raise UniversalModelError(
                    f"TorchScript inference failed on {self._device_id}: {truncate(str(exc), 500)}"
                ) from exc
            return self._torch_to_native(result)
        if self.framework == "sklearn":
            if len(inputs) != 1:
                raise UniversalModelError("scikit-learn models expect exactly one input array.")
            proba = bool(kwargs.pop("predict_proba", False))
            array = np.asarray(inputs[0])
            if array.ndim == 1 and self._sk_n_features is not None and array.shape[0] == self._sk_n_features:
                array = array.reshape(1, -1)
            if proba:
                if not hasattr(self._sk_estimator, "predict_proba"):
                    raise UniversalModelError(f"{self._sk_class} does not implement predict_proba().")
                result = self._sk_estimator.predict_proba(array)
            else:
                result = self._sk_estimator.predict(array)
            return to_jsonable(result)
        raise UniversalModelError(f"Unsupported framework {self.framework!r}")  # pragma: no cover

    def predict_proba(self, *inputs: Any) -> Any:
        """Class probabilities for scikit-learn models."""
        if self.framework != "sklearn":
            raise UniversalModelError("predict_proba() is only supported for scikit-learn models.")
        return self.predict(*inputs, predict_proba=True)

    def predict_json(self, *inputs: Any, **kwargs: Any) -> Dict[str, Any]:
        """Run inference and return a JSON-friendly result payload."""
        if self.framework == "onnx":
            values = self._coerce_onnx_inputs(inputs)
            seed = int(kwargs.pop("seed", 0) or 0)
            batch_size = kwargs.pop("batch_size", None)
            outputs, random_names = self._onnx_predict(values, seed=seed, batch_size=batch_size)
            return {
                "provider": self.provider,
                "outputs": {
                    name: {
                        "shape": list(array.shape),
                        "dtype": str(array.dtype),
                        "data": _array_to_wire(array),
                    }
                    for name, array in outputs.items()
                },
                "random_inputs": random_names,
            }
        if self.framework == "sklearn":
            proba = bool(kwargs.pop("predict_proba", False))
            result = self.predict(*inputs, predict_proba=proba)
            return {"outputs": to_jsonable(result)}
        result = self.predict(*inputs, **kwargs)
        return {"outputs": to_jsonable(result)}

    def _coerce_onnx_inputs(self, inputs: Tuple[Any, ...]) -> Optional[Dict[str, Any]]:
        if not inputs or (len(inputs) == 1 and inputs[0] is None):
            return None
        if len(inputs) == 1 and isinstance(inputs[0], Mapping):
            return dict(inputs[0])
        if len(inputs) > len(self._input_names):
            raise UniversalModelError(
                f"Model has {len(self._input_names)} input(s) ({', '.join(self._input_names)}); "
                f"got {len(inputs)} positional inputs."
            )
        return {name: value for name, value in zip(self._input_names, inputs)}

    def _to_torch_tensor(self, value: Any) -> Any:
        torch = self._ts_torch
        if isinstance(value, torch.Tensor):
            return value.to(self._ts_device)
        array = np.asarray(value)
        if array.dtype == object or array.dtype.kind in ("U", "S"):
            raise UniversalModelError("TorchScript inputs must be numeric arrays.")
        if array.dtype == np.float64:
            array = array.astype(np.float32)
        elif array.dtype.kind == "f" and array.dtype not in (np.float16, np.float32, np.float64):
            array = array.astype(np.float32)
        elif array.dtype.kind in ("i", "u"):
            array = array.astype(np.int64)
        elif array.dtype.kind == "b":
            array = array.astype(np.bool_)
        tensor = torch.from_numpy(np.ascontiguousarray(array)).to(self._ts_device)
        return tensor

    def _torch_to_native(self, value: Any) -> Any:
        torch = self._ts_torch
        if isinstance(value, torch.Tensor):
            return value.detach().cpu().numpy()
        if isinstance(value, (list, tuple)):
            return [self._torch_to_native(item) for item in value]
        if isinstance(value, Mapping):
            return {str(key): self._torch_to_native(item) for key, item in value.items()}
        return value
