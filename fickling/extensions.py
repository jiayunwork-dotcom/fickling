"""Static resolution and verification of pickle EXT1/EXT2/EXT4 opcodes.

A pickle ``EXTn`` opcode references a *code* registered with :mod:`copyreg`
(``copyreg.add_extension``).  At unpickling time CPython resolves the code with
``copyreg._inverted_registry`` (a ``code -> (module, qualified_name)`` mapping),
imports the module, walks the qualified name, and caches the resulting object in
``copyreg._extension_cache``.

The security problem this module solves is one of *identity*: the analyzer must
know exactly which object an EXT opcode will resolve to, without importing the
target module or evaluating any of its attributes (that would execute code
during a supposedly static check), and the loader must unpickle the same object
that was checked even if another thread mutates the process-wide tables in
between (TOCTOU).

Design:

* :func:`resolve_extension` performs a *static* resolution.  It reads only
  :mod:`copyreg`'s process-wide tables.  The target module is never imported and
  no dynamic ``getattr`` is evaluated: the identity of a cached object is read
  through the slot descriptors that back ``__module__`` / ``__qualname__`` on
  ordinary classes and functions, which cannot run user-defined descriptors.
  Anything whose identity cannot be established that way is rejected rather than
  guessed at.
* :func:`snapshot_extension_tables` / :func:`verify_extension_bindings` give the
  loader a cheap, lock-free re-check that the tables observed during analysis
  still describe the same objects immediately before deserialization.
* The loader then unpickles a rewritten byte stream in which every checked EXT
  opcode is replaced by the resolved ``GLOBAL module name`` pair, so the
  unpickler never re-consults the mutable registry/cache for that opcode.  The
  process-wide tables are never cleared, overwritten or temporarily replaced.
"""

from __future__ import annotations

import copyreg
import types
from dataclasses import dataclass, field

# EXT1/EXT2/EXT4 carry 1/2/4-byte unsigned integer codes.
MIN_EXTENSION_CODE = 0
MAX_EXTENSION_CODE = 0xFFFFFFFF


class ExtensionResolutionError(Exception):
    """Base class for failures to statically establish an EXT opcode's identity."""

    def __init__(self, code: int, reason: str):
        self.code = code
        self.reason = reason
        super().__init__(f"extension code {code}: {reason}")


class UnregisteredExtensionError(ExtensionResolutionError):
    """The code is not present in ``copyreg._inverted_registry``."""


class IllegalExtensionCodeError(ExtensionResolutionError):
    """The code cannot be carried by any legal EXT1/EXT2/EXT4 opcode."""


class ExtensionIdentityError(ExtensionResolutionError):
    """The registry and the extension cache disagree, or identity is unknowable."""


@dataclass(frozen=True, slots=True)
class ExtensionBinding:
    """The identity established for one EXT code during a static interpretation."""

    code: int
    module: str
    qualified_name: str
    # id() of the cached object at check time, or None if the code was not cached
    # yet (a benign state: CPython populates the cache on first resolution).
    cached_object_id: int | None
    was_cached: bool

    @property
    def global_reference(self) -> tuple[str, str]:
        return self.module, self.qualified_name


@dataclass(frozen=True, slots=True)
class ExtensionDrift:
    """A single reason a previously checked binding can no longer be honored."""

    code: int
    reason: str

    def __str__(self) -> str:
        return f"extension code {self.code}: {self.reason}"


@dataclass(frozen=True, slots=True)
class ExtensionTableSnapshot:
    """Point-in-time identity of the process-wide copyreg tables.

    Holding the table objects themselves (not a copied mapping) lets
    :func:`verify_extension_bindings` detect whole-table replacement with an
    identity comparison, while individual entries are re-checked by key.
    """

    registry_id: int
    cache_id: int
    registry: dict[int, tuple[str, str]] = field(repr=False)
    cache: dict[int, object] = field(repr=False)

    def tables_replaced(self) -> bool:
        return (
            id(copyreg._inverted_registry) != self.registry_id
            or id(copyreg._extension_cache) != self.cache_id
        )


def snapshot_extension_tables() -> ExtensionTableSnapshot:
    registry = copyreg._inverted_registry
    cache = copyreg._extension_cache
    return ExtensionTableSnapshot(
        registry_id=id(registry),
        cache_id=id(cache),
        registry=registry,
        cache=cache,
    )


def _find_descriptor(klass: type, attribute: str) -> object | None:
    """Return *attribute*'s data descriptor from *klass*'s MRO, or None."""
    for base in klass.__mro__:
        descriptor = base.__dict__.get(attribute)
        if descriptor is not None:
            return descriptor
    return None


# The exact built-in slot descriptors that store class/function identity
# metadata.  Reading these cannot run user code: they are C-level getset/member
# descriptors shipped with the interpreter, not overridable Python attributes.
# A class whose metaclass replaces them with something custom is deliberately
# treated as unconfirmable (and thus rejected) rather than risk executing it.
_CLASS_MODULE_DESCRIPTOR = type.__dict__["__module__"]
_CLASS_QUALNAME_DESCRIPTOR = type.__dict__["__qualname__"]
_FUNCTION_MODULE_DESCRIPTOR = types.FunctionType.__dict__["__module__"]
_FUNCTION_QUALNAME_DESCRIPTOR = types.FunctionType.__dict__["__qualname__"]


def _static_object_identity(obj: object) -> tuple[str, str] | None:
    """Return ``(module, qualified_name)`` for *obj* without running user code.

    The values are read through the fixed C-level data descriptors that back
    ``__module__`` and ``__qualname__`` on ordinary user classes and plain
    (non-builtin) functions.  Reading a slot descriptor returns stored metadata;
    it cannot invoke a class-defined ``__getattribute__`` or a data descriptor
    planted on the target.

    For a class the descriptors are fetched directly from ``type`` (a custom
    metaclass that overrides them fails the exact-identity check below and the
    object is refused); for a plain function they come from ``FunctionType``.
    Builtins, callable instances and anything exotic return ``None`` so the
    caller treats the identity as unconfirmable and rejects it.
    """
    if isinstance(obj, type):
        obj_type = type(obj)
        # A metaclass overriding the metadata slots would shadow these on lookup;
        # require the standard descriptors to still be the ones in force.
        meta_module = _find_descriptor(obj_type, "__module__")
        meta_qualname = _find_descriptor(obj_type, "__qualname__")
        if meta_module is not _CLASS_MODULE_DESCRIPTOR:
            return None
        if meta_qualname is not _CLASS_QUALNAME_DESCRIPTOR:
            return None
        try:
            module = _CLASS_MODULE_DESCRIPTOR.__get__(obj, obj_type)
            qualified_name = _CLASS_QUALNAME_DESCRIPTOR.__get__(obj, obj_type)
        except Exception:  # noqa: BLE001 - any failure means identity is unknowable
            return None
    elif type(obj) is types.FunctionType:
        try:
            module = _FUNCTION_MODULE_DESCRIPTOR.__get__(obj, types.FunctionType)
            qualified_name = _FUNCTION_QUALNAME_DESCRIPTOR.__get__(obj, types.FunctionType)
        except Exception:  # noqa: BLE001 - any failure means identity is unknowable
            return None
    else:
        # Builtin functions, instances with custom __getattribute__, and other
        # callables expose no statically trustworthy identity metadata.
        return None
    if not isinstance(module, str) or not isinstance(qualified_name, str):
        return None
    if not module or not qualified_name:
        return None
    return module, qualified_name


def resolve_extension(code: int) -> ExtensionBinding:
    """Statically resolve an EXT *code* to the object identity it denotes.

    Raises an :class:`ExtensionResolutionError` subclass when the identity
    cannot be established.  Never imports a module and never evaluates a dynamic
    attribute of the target.
    """
    if isinstance(code, bool) or not isinstance(code, int):
        raise IllegalExtensionCodeError(code, "extension code is not an integer")
    if not MIN_EXTENSION_CODE <= code <= MAX_EXTENSION_CODE:
        raise IllegalExtensionCodeError(
            code,
            f"code is outside the legal unsigned 32-bit range "
            f"[{MIN_EXTENSION_CODE}, {MAX_EXTENSION_CODE}]",
        )

    registry = copyreg._inverted_registry
    if code not in registry:
        raise UnregisteredExtensionError(
            code, "code is not registered in copyreg._inverted_registry"
        )
    entry = registry[code]
    if (
        not isinstance(entry, tuple)
        or len(entry) != 2
        or not all(isinstance(part, str) and part for part in entry)
    ):
        raise ExtensionIdentityError(
            code,
            f"registry entry is not a (module, qualified_name) pair of non-empty "
            f"strings: {entry!r}",
        )
    module, qualified_name = entry

    cache = copyreg._extension_cache
    cached_object = cache.get(code)
    cached_object_id = None
    was_cached = False
    if cached_object is not None:
        was_cached = True
        cached_object_id = id(cached_object)
        cached_identity = _static_object_identity(cached_object)
        if cached_identity is None:
            raise ExtensionIdentityError(
                code,
                "extension cache holds an object whose module/qualified name cannot be "
                "statically confirmed; refusing to guess its identity",
            )
        if cached_identity != (module, qualified_name):
            # This covers two distinct cases:
            # * a real import alias (the registry says ``os.path.join`` while the
            #   function's own metadata says ``posixpath.join``): both names may
            #   legitimately denote the same object, so the cache/registry
            #   agreement cannot be proven statically;
            # * a genuine swap of the cache entry for a different object.
            # The analyzer cannot distinguish them without importing the target
            # module, which a static check must not do, so both are refused.
            raise ExtensionIdentityError(
                code,
                f"extension cache object {cached_identity[0]}.{cached_identity[1]} "
                f"cannot be statically proven to be the registry entry "
                f"{module}.{qualified_name} (identity mismatch or import alias)",
            )

    return ExtensionBinding(
        code=code,
        module=module,
        qualified_name=qualified_name,
        cached_object_id=cached_object_id,
        was_cached=was_cached,
    )


def verify_extension_bindings(
    bindings: dict[int, ExtensionBinding], snapshot: ExtensionTableSnapshot
) -> list[ExtensionDrift]:
    """Re-check, immediately before unpickling, that *bindings* still hold.

    Returns the list of :class:`ExtensionDrift` findings (empty means the
    checked identities are still in force).  Read-only: the registry and the
    extension cache are never modified.
    """
    drift: list[ExtensionDrift] = []
    if not bindings:
        return drift
    if snapshot.tables_replaced():
        drift.extend(
            ExtensionDrift(code, "the copyreg extension tables were replaced after analysis")
            for code in bindings
        )
        return drift

    registry = copyreg._inverted_registry
    cache = copyreg._extension_cache
    for code, binding in bindings.items():
        if code not in registry:
            drift.append(
                ExtensionDrift(code, "the code was removed from copyreg._inverted_registry")
            )
            continue
        entry = registry[code]
        if not isinstance(entry, tuple) or len(entry) != 2:
            drift.append(ExtensionDrift(code, f"registry entry is malformed: {entry!r}"))
            continue
        if tuple(entry) != (binding.module, binding.qualified_name):
            drift.append(
                ExtensionDrift(
                    code,
                    f"registry rebinding from {binding.module}.{binding.qualified_name} "
                    f"to {entry[0]}.{entry[1]}",
                )
            )
            continue
        current_cached = cache.get(code)
        if binding.was_cached:
            if current_cached is None:
                drift.append(ExtensionDrift(code, "the checked extension cache entry was removed"))
            elif id(current_cached) != binding.cached_object_id:
                drift.append(
                    ExtensionDrift(code, "the extension cache entry was replaced by another object")
                )
        # A code that was uncached at check time may legitimately become cached
        # afterwards (CPython populates the cache on first resolution).  The
        # loader pins such codes to their GLOBAL identity and never consults this
        # cache entry, so benign population is not drift; only the registry
        # binding itself changing is, and that was checked above.
    return drift
