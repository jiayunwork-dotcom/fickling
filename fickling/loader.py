import copy
import json
import pickle
import warnings
import zipfile
from io import BytesIO
from os import PathLike
from pathlib import PurePosixPath
from typing import BinaryIO

from fickling.analysis import AnalysisResults, Analyzer, Severity, check_safety
from fickling.exception import UnsafeFileError
from fickling.fickle import (
    EmptyPickleError,
    InterpretationError,
    Pickled,
    PickleDecodeError,
    SharedMemoState,
    StackedPickle,
    Stop,
)


class RelaxedZipFile(zipfile.ZipFile):
    """A ZipFile subclass that ignores CRC validation errors.

    Matches PyTorch's lenient ZIP parsing behavior. Uses CPython's
    internal _expected_crc attribute on ZipExtFile — guarded by hasattr
    so it degrades to standard CRC-checked behavior if the attribute
    is renamed in a future Python version.
    """

    def open(self, name, mode="r", pwd=None, *, force_zip64=False):
        """Open a member with CRC validation disabled."""
        f = super().open(name, mode, pwd, force_zip64=force_zip64)
        if hasattr(f, "_expected_crc"):
            f._expected_crc = None
        else:
            warnings.warn(
                "RelaxedZipFile: _expected_crc not found on ZipExtFile. "
                "CRC validation is still enabled. This may cause failures "
                "scanning PyTorch model files with CRC mismatches.",
                RuntimeWarning,
                stacklevel=2,
            )
        return f


# Save the original pickle.loads before any hooks can replace it.
# loader.load() must use the real pickle.loads for final deserialization,
# otherwise hooking pickle.loads causes infinite recursion.
_original_pickle_loads = pickle.loads


def load(
    file,
    max_acceptable_severity=Severity.LIKELY_SAFE,
    print_results=False,
    json_output_path=None,
    *args,
    **kwargs,
):
    """Exposed as fickling.load()"""
    pickled_data = Pickled.load(file, fail_on_decode_error=False)
    result = check_safety(pickled=pickled_data, json_output_path=json_output_path)
    if result.severity <= max_acceptable_severity and not pickled_data.has_invalid_opcode:
        # We don't do pickle.load(file) because it could allow for a race
        # condition where the file we check is not the same that gets
        # loaded after the analysis.
        return _original_pickle_loads(pickled_data.dumps(), *args, **kwargs)
    if pickled_data.has_invalid_opcode:
        raise UnsafeFileError(
            file,
            "This file contains an invalid opcode sequence. It is "
            "either corrupted or maliciously attempting to bypass "
            "pickle analysis tools",
        )
    raise UnsafeFileError(file, result.to_dict())


def loads(
    data,
    max_acceptable_severity=Severity.LIKELY_SAFE,
    print_results=False,
    json_output_path=None,
    *args,
    **kwargs,
):
    """Exposed as fickling.loads()

    Safely loads a pickle from bytes data after performing security analysis.

    Args:
        data: Bytes data containing the pickled object
        max_acceptable_severity: Maximum acceptable severity level (default: LIKELY_SAFE)
        print_results: Whether to print analysis results (default: False)
        json_output_path: Optional path to write JSON analysis results
        *args: Additional arguments passed to pickle.loads()
        **kwargs: Additional keyword arguments passed to pickle.loads()

    Returns:
        The unpickled object

    Raises:
        UnsafeFileError: If the pickle data is unsafe or contains invalid opcodes
    """
    # Convert bytes to file-like object
    file = BytesIO(data)

    # Reuse existing load() function which already handles all the logic
    return load(
        file,
        *args,
        max_acceptable_severity=max_acceptable_severity,
        print_results=print_results,
        json_output_path=json_output_path,
        **kwargs,
    )


class ScanResult:
    """Result of scanning a file or archive for malicious pickle content."""

    def __init__(
        self,
        filepath: str,
        severity: Severity,
        results: list[AnalysisResults],
        errors: list[str],
        *,
        stream_complete: bool = True,
        mode: str = "independent",
        shared_memo_state: SharedMemoState | None = None,
    ):
        self.filepath = filepath
        self.severity = severity
        self.results = results
        self.errors = errors
        # False means a segment failed and later bytes were not analyzed.
        self.stream_complete = stream_complete
        self.complete = stream_complete
        self.completed = stream_complete
        self.incomplete = not stream_complete
        self.mode = mode
        self.shared_memo = mode == "shared_memo"
        self.shared_memo_state = shared_memo_state

    @property
    def is_safe(self) -> bool:
        return self.stream_complete and not self.errors and self.severity <= Severity.LIKELY_SAFE

    @property
    def is_complete(self) -> bool:
        return self.stream_complete

    def __bool__(self) -> bool:
        return self.is_safe

    def __repr__(self) -> str:
        return (
            f"ScanResult(filepath={self.filepath!r}, "
            f"severity={self.severity.name}, "
            f"results={len(self.results)}, errors={len(self.errors)}, "
            f"stream_complete={self.stream_complete})"
        )

    def to_dict(self, *, include_segments: bool = True) -> dict:
        data = {
            "filepath": self.filepath,
            "mode": self.mode,
            "shared_memo": self.shared_memo,
            "severity": self.severity.name,
            "total_severity": self.severity.name,
            "stream_complete": self.stream_complete,
            "complete": self.stream_complete,
            "completed": self.stream_complete,
            "incomplete": not self.stream_complete,
            "errors": list(self.errors),
            "segment_count": len(self.results),
        }
        if self.shared_memo_state is not None:
            data["shared_memo_state"] = self.shared_memo_state.size_report()
        if include_segments:
            segments = []
            for index, result in enumerate(self.results):
                segment = result.to_dict()
                segment["segment_index"] = index
                segment["index"] = index
                segment["findings"] = [
                    item.to_dict()
                    for item in result.results
                    if item.severity > Severity.LIKELY_SAFE
                ]
                segments.append(segment)
            data["segments"] = segments
            data["segment_results"] = segments
            # "results" is an obvious alias and remains in stream order.
            data["results"] = segments
        return data


SHARED_MEMO_MODE_NAMES = frozenset(
    {
        "shared",
        "shared-memo",
        "shared_memo",
        "shared-memo-stream",
        "shared_memo_stream",
        "memo-stream",
        "memo_stream",
        "stream",
    }
)


def shared_memo_enabled(
    shared_memo: bool | str | None = False,
    mode: str | None = None,
    stream_mode: str | None = None,
    shared_memo_stream: bool | str | None = None,
) -> bool:
    """Interpret the several explicit spelling aliases for the scan mode."""
    candidates = [shared_memo, mode, stream_mode, shared_memo_stream]
    for value in candidates:
        if isinstance(value, str) and value.strip().lower() in SHARED_MEMO_MODE_NAMES:
            return True
        if value is True:
            return True
    return False


def scan_file(
    filepath: str,
    graceful: bool = False,
    json_output_path: str | None = None,
    shared_memo: bool | str | None = False,
    *,
    mode: str | None = None,
    stream: bool | str | None = None,
    stream_mode: str | None = None,
    memo: str | None = None,
    memo_mode: str | None = None,
    shared: bool | None = None,
    shared_memo_stream: bool | str | None = None,
    shared_memo_mode: str | None = None,
    evidence: bool = False,
    analyzer: Analyzer | None = None,
    shared_state: SharedMemoState | None = None,
    memo_state: SharedMemoState | None = None,
    **options,
) -> ScanResult:
    """Scan a file for malicious pickle content.

    Args:
        filepath: Path to the file to scan
        graceful: If True, continue on parse errors and report them.
                  If False, raise exceptions on parse errors.
        json_output_path: Optional path to write JSON analysis results
        shared_memo: Explicitly scan STOP-separated objects as loads from one
                  Unpickler, preserving PUT/GET/MEMOIZE state across segments.
        mode: Alternative mode spelling; ``"shared_memo"`` selects this mode.
        shared_state: Optional persistent state to continue an existing stream.

    In shared-memo mode, graceful scanning stops at the first failed segment,
    retains completed segments, and marks the returned stream incomplete.

    Returns:
        ScanResult with severity, results list, and errors list
    """
    use_shared_memo = shared_memo_enabled(
        shared_memo,
        mode or memo or memo_mode or shared_memo_mode,
        stream_mode,
        shared_memo_stream if shared_memo_stream is not None else stream,
    ) or bool(shared)
    use_shared_memo = use_shared_memo or any(
        bool(options.get(name))
        for name in (
            "use_shared_memo",
            "shared_memo_scan",
            "stream_scan",
            "memo_scan",
            "shared_memo_stream_mode",
        )
    )
    state = shared_state or memo_state
    try:
        with open(filepath, "rb") as f:
            data = f.read()
    except OSError as e:
        if graceful:
            return ScanResult(
                filepath=filepath,
                severity=Severity.SUSPICIOUS,
                results=[],
                errors=[f"File error ({type(e).__name__}): {e!s}"],
                stream_complete=False,
                mode="shared_memo" if use_shared_memo else "independent",
            )
        raise
    if use_shared_memo:
        return _scan_shared_bytes(
            filepath,
            data,
            graceful,
            json_output_path,
            evidence=evidence,
            analyzer=analyzer,
            state=state,
        )
    return _scan_bytes(filepath, data, graceful, json_output_path)


def scan_zip_archive(
    filepath: str,
    graceful: bool = False,
    json_output_path: str | None = None,
    shared_memo: bool | str | None = False,
    **mode_kwargs,
) -> dict[str, ScanResult]:
    """Scan a ZIP archive for malicious raw pickle content.

    Scans each file within the archive that has a raw pickle-related extension
    (.pkl, .pickle, .bin).

    This uses Python's zipfile parser, so use it for archives that will also be
    read with zipfile. For PyTorch checkpoints, use PyTorchModelWrapper instead.

    Only ZIP archives are supported; for TAR or 7z archives, see fickling.polyglot.

    Args:
        filepath: Path to the ZIP archive to scan
        graceful: If True, continue on parse errors and report them
        json_output_path: Optional path to write JSON analysis results

    Returns:
        Dict mapping archive member names to their ScanResults
    """
    results: dict[str, ScanResult] = {}
    use_shared_memo = shared_memo_enabled(shared_memo, **mode_kwargs)
    pickle_extensions = {".pkl", ".pickle", ".bin"}

    try:
        with RelaxedZipFile(filepath, "r") as archive:
            for info in archive.infolist():
                if info.is_dir():
                    continue
                ext = PurePosixPath(info.filename).suffix.lower()
                if ext not in pickle_extensions:
                    continue

                try:
                    data = archive.read(info)
                except (zipfile.BadZipFile, OSError) as e:
                    if graceful:
                        results[info.filename] = ScanResult(
                            filepath=info.filename,
                            severity=Severity.SUSPICIOUS,
                            results=[],
                            errors=[f"Read error ({type(e).__name__}): {e!s}"],
                        )
                        continue
                    raise

                if use_shared_memo:
                    results[info.filename] = _scan_shared_bytes(
                        info.filename, data, graceful, json_output_path
                    )
                else:
                    results[info.filename] = _scan_bytes(
                        info.filename, data, graceful, json_output_path
                    )
    except (zipfile.BadZipFile, OSError) as e:
        if not graceful:
            raise
        results["<archive>"] = ScanResult(
            filepath=filepath,
            severity=Severity.SUSPICIOUS,
            results=[],
            errors=[f"Archive error ({type(e).__name__}): {e!s}"],
        )

    return results


def _scan_bytes(
    name: str,
    data: bytes,
    graceful: bool,
    json_output_path: str | None,
) -> ScanResult:
    """Scan bytes data for malicious pickle content."""
    results: list[AnalysisResults] = []
    errors: list[str] = []
    overall_severity = Severity.LIKELY_SAFE

    try:
        stacked = StackedPickle.load(BytesIO(data), fail_on_decode_error=not graceful)
        for pickled in stacked:
            try:
                result = check_safety(pickled, json_output_path=json_output_path)
                results.append(result)
                overall_severity = max(overall_severity, result.severity)
            except Exception as e:
                if graceful:
                    errors.append(f"Analysis error ({type(e).__name__}): {e!s}")
                    overall_severity = max(overall_severity, Severity.LIKELY_UNSAFE)
                else:
                    raise
    except PickleDecodeError as e:
        if graceful:
            errors.append(f"Parse error ({type(e).__name__}): {e!s}")
            overall_severity = max(overall_severity, Severity.SUSPICIOUS)
        else:
            raise
    except Exception as e:
        if graceful:
            errors.append(f"Unexpected error ({type(e).__name__}): {e!s}")
            overall_severity = max(overall_severity, Severity.LIKELY_UNSAFE)
        else:
            raise

    return ScanResult(
        filepath=name,
        severity=overall_severity,
        results=results,
        errors=errors,
    )


def scan_bytes(
    data: bytes | BinaryIO,
    graceful: bool = False,
    json_output_path: str | None = None,
    shared_memo: bool | str | None = False,
    **mode_kwargs,
) -> ScanResult:
    """Scan pickle bytes using either independent or shared-memo mode."""
    use_shared_memo = shared_memo_enabled(
        shared_memo,
        mode_kwargs.get("mode") or mode_kwargs.get("memo") or mode_kwargs.get("memo_mode"),
        mode_kwargs.get("stream_mode"),
        mode_kwargs.get("shared_memo_stream", mode_kwargs.get("stream")),
    ) or bool(mode_kwargs.get("shared"))
    if use_shared_memo:
        return _scan_shared_bytes(
            "<bytes>",
            data,
            graceful,
            json_output_path,
            evidence=bool(mode_kwargs.get("evidence", False)),
            analyzer=mode_kwargs.get("analyzer"),
            state=mode_kwargs.get("shared_state") or mode_kwargs.get("memo_state"),
        )
    raw = data.read() if hasattr(data, "read") else bytes(data)
    return _scan_bytes("<bytes>", raw, graceful, json_output_path)


def scan_shared_memo_stream(
    data: bytes | BinaryIO | str | PathLike,
    graceful: bool = False,
    json_output_path: str | None = None,
    *,
    evidence: bool = False,
    analyzer: Analyzer | None = None,
    state: SharedMemoState | None = None,
    name: str | None = None,
) -> ScanResult:
    """Scan STOP-separated objects as consecutive loads from one Unpickler."""
    if isinstance(data, (str, PathLike)):
        path = str(data)
        with open(path, "rb") as stream:
            raw = stream.read()
        return _scan_shared_bytes(
            name or path,
            raw,
            graceful,
            json_output_path,
            evidence=evidence,
            analyzer=analyzer,
            state=state,
        )
    return _scan_shared_bytes(
        name or "<shared-memo-stream>",
        data,
        graceful,
        json_output_path,
        evidence=evidence,
        analyzer=analyzer,
        state=state,
    )


# Descriptive aliases for callers/tests discovering the API by feature name.
scan_shared_memo_bytes = scan_shared_memo_stream
scan_shared_memo = scan_shared_memo_stream
scan_memo_stream = scan_shared_memo_stream


def scan_shared_memo_file(
    filepath: str,
    graceful: bool = False,
    json_output_path: str | None = None,
    *,
    evidence: bool = False,
    analyzer: Analyzer | None = None,
) -> ScanResult:
    """File wrapper around :func:`scan_shared_memo_stream`."""
    return scan_file(
        filepath,
        graceful=graceful,
        json_output_path=json_output_path,
        shared_memo=True,
        evidence=evidence,
        analyzer=analyzer,
    )


def _write_scan_json(json_output_path: str | None, scan_result: ScanResult) -> None:
    if json_output_path is None:
        return
    with open(json_output_path, "w", encoding="utf-8") as json_file:
        json.dump(scan_result.to_dict(), json_file, indent=2)
        json_file.write("\n")


def _analyze_shared_segment(
    pickled: Pickled,
    state: SharedMemoState,
    *,
    evidence: bool,
    analyzer: Analyzer | None,
) -> AnalysisResults:
    """Interpret and analyze one segment using the persistent shared memo."""
    interpreter = state.interpreter(pickled, evidence=evidence)
    interpreter.run()

    # A real Unpickler.load only returns after STOP.  EOF before STOP makes the
    # stream truncated and prevents treating the symbolic state as complete.
    if not any(isinstance(opcode, Stop) for opcode in pickled):
        raise PickleDecodeError("Shared-memo stream segment is not terminated by STOP")

    state.next_variable_id = interpreter.next_variable_id
    state.total_opcodes += interpreter._opcode_count
    state.segments_completed += 1
    pickled._ast = interpreter.to_ast()
    pickled._has_cycles = interpreter._has_cycle
    pickled._fickling_shared_memo_state = state

    result = check_safety(
        pickled,
        analyzer=analyzer,
        evidence=evidence,
        shared_memo_state=state,
        interpreter=interpreter,
    )

    # Freeze the segment's symbolic AST after its report has been generated.
    # Later alias mutations operate on the live objects retained by ``state``;
    # this O(segment) copy keeps the already-produced segment view historical
    # without copying the whole stream into every new segment.
    pickled._ast = copy.deepcopy(pickled._ast)
    pickled._properties = None
    pickled._evidence_properties = None
    return result


def _scan_shared_bytes(
    name: str,
    data: bytes | BinaryIO,
    graceful: bool,
    json_output_path: str | None,
    *,
    evidence: bool = False,
    analyzer: Analyzer | None = None,
    state: SharedMemoState | None = None,
) -> ScanResult:
    """Shared-memo implementation used by bytes and file APIs."""
    state = state or SharedMemoState()
    results: list[AnalysisResults] = []
    errors: list[str] = []
    overall_severity = Severity.LIKELY_SAFE
    stream_complete = True
    stream = data if hasattr(data, "read") else BytesIO(bytes(data))

    try:
        segment_index = 0
        while True:
            try:
                pickled = Pickled.load(stream, fail_on_decode_error=True)
            except EmptyPickleError:
                # Pickled.load resets the stream to the start of the failed
                # parse.  A clean EOF is normal; non-empty unparsed bytes are a
                # decode failure in explicit shared-memo mode.
                remaining = stream.read() if hasattr(stream, "read") else b""
                if remaining:
                    raise PickleDecodeError(
                        f"Undecodable opcode data remains after segment {segment_index}"
                    ) from None
                break
            if len(pickled) == 0:
                break
            result = _analyze_shared_segment(
                pickled,
                state,
                evidence=evidence,
                analyzer=analyzer,
            )
            results.append(result)
            overall_severity = max(overall_severity, result.severity)
            segment_index += 1

        if not results:
            raise EmptyPickleError("No pickle files detected")
    except InterpretationError as e:
        stream_complete = False
        message = (
            f"Interpretation error ({type(e).__name__}): {e!s}; "
            "shared-memo stream analysis stopped and the stream is not fully analyzed"
        )
        errors.append(message)
        overall_severity = max(overall_severity, Severity.LIKELY_UNSAFE)
        if not graceful:
            _write_scan_json(
                json_output_path,
                ScanResult(
                    name,
                    overall_severity,
                    results,
                    errors,
                    stream_complete=False,
                    mode="shared_memo",
                    shared_memo_state=state,
                ),
            )
            raise
    except PickleDecodeError as e:
        stream_complete = False
        message = (
            f"Parse error ({type(e).__name__}): {e!s}; "
            "shared-memo stream analysis stopped and the stream is not fully analyzed"
        )
        errors.append(message)
        # A decode boundary hides all later shared-memo state, so this is more
        # severe than an isolated parse warning in independent-segment mode.
        overall_severity = max(overall_severity, Severity.LIKELY_UNSAFE)
        if not graceful:
            _write_scan_json(
                json_output_path,
                ScanResult(
                    name,
                    overall_severity,
                    results,
                    errors,
                    stream_complete=False,
                    mode="shared_memo",
                    shared_memo_state=state,
                ),
            )
            raise
    except Exception as e:
        stream_complete = False
        message = (
            f"Analysis error ({type(e).__name__}): {e!s}; "
            "shared-memo stream analysis stopped and the stream is not fully analyzed"
        )
        errors.append(message)
        overall_severity = max(overall_severity, Severity.LIKELY_UNSAFE)
        if not graceful:
            _write_scan_json(
                json_output_path,
                ScanResult(
                    name,
                    overall_severity,
                    results,
                    errors,
                    stream_complete=False,
                    mode="shared_memo",
                    shared_memo_state=state,
                ),
            )
            raise

    scan_result = ScanResult(
        filepath=name,
        severity=overall_severity,
        results=results,
        errors=errors,
        stream_complete=stream_complete,
        mode="shared_memo",
        shared_memo_state=state,
    )
    _write_scan_json(json_output_path, scan_result)
    return scan_result
