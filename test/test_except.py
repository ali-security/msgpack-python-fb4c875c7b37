#!/usr/bin/env python

from pytest import raises
from msgpack import packb, unpackb, Unpacker, FormatError, StackError, OutOfData

import datetime
import sys


class DummyException(Exception):
    pass


def test_raise_on_find_unsupported_value():
    with raises(TypeError):
        packb(datetime.datetime.now())


def test_raise_from_object_hook():
    def hook(obj):
        raise DummyException

    raises(DummyException, unpackb, packb({}), object_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": "buzz"}), object_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": "buzz"}), object_pairs_hook=hook)
    raises(DummyException, unpackb, packb({"fizz": {"buzz": "spam"}}), object_hook=hook)
    raises(
        DummyException,
        unpackb,
        packb({"fizz": {"buzz": "spam"}}),
        object_pairs_hook=hook,
    )

    up = Unpacker(object_hook=hook)

    def up_unpack(x):
        up.feed(x)
        return up.unpack()

    raises(DummyException, up_unpack, packb({}))
    raises(DummyException, up_unpack, packb({"fizz": "buzz"}))
    raises(DummyException, up_unpack, packb({"fizz": "buzz"}))
    raises(DummyException, up_unpack, packb({"fizz": {"buzz": "spam"}}))
    raises(
        DummyException,
        up_unpack,
        packb({"fizz": {"buzz": "spam"}}),
    )


def test_invalidvalue():
    incomplete = b"\xd9\x97#DL_"  # raw8 - length=0x97
    with raises(ValueError):
        unpackb(incomplete)

    with raises(OutOfData):
        unpacker = Unpacker()
        unpacker.feed(incomplete)
        unpacker.unpack()

    with raises(FormatError):
        unpackb(b"\xc1")  # (undefined tag)

    with raises(FormatError):
        unpackb(b"\x91\xc1")  # fixarray(len=1) [ (undefined tag) ]

    with raises(StackError):
        unpackb(b"\x91" * 3000)  # nested fixarray(len=1)


def test_strict_map_key():
    valid = {"unicode": 1, b"bytes": 2}
    packed = packb(valid, use_bin_type=True)
    assert valid == unpackb(packed, raw=False, strict_map_key=True)

    invalid = {42: 1}
    packed = packb(invalid, use_bin_type=True)
    with raises(ValueError):
        unpackb(packed, raw=False, strict_map_key=True)


def test_unpacker_should_not_crash_after_exception():
    up = Unpacker()  # default: strict_map_key=True
    up.feed(b"\x83\x73\xc4\x00")  # fixmap(3): int key (rejected) + empty bin8
    try:
        up.unpack()  # ValueError: int is not allowed for map key ...
    except Exception:
        pass
    up.skip()  # SIGSEGV (resumes from a corrupt parser context)


def test_unpacker_should_not_crash_unpacking_after_exception():
    up = Unpacker()  # default: strict_map_key=True
    up.feed(b"\x83\x73\xc4\x00")  # fixmap(3): int key (rejected) + empty bin8
    with raises(ValueError):
        up.unpack()
    up.unpack()  # SIGSEGV (resumes from a corrupt parser context)


def test_unpacker_should_not_crash_after_hook_exception():
    def hook(obj):
        raise DummyException

    for kwargs, packed in [
        ({"object_hook": hook}, b"\x81\xa1a\xc4\x00"),  # {"a": b""}
        ({"object_pairs_hook": hook}, b"\x81\xa1a\xc4\x00"),  # {"a": b""}
        ({"list_hook": hook}, b"\x91\xc4\x00"),  # [b""]
    ]:
        up = Unpacker(**kwargs)
        up.feed(packed)
        with raises(DummyException):
            up.unpack()
        # The failed parse ended on an empty bin8; resuming the corrupt parser
        # context wrote past the container and read far beyond the buffer.
        up.feed(b"\xc0")
        for _ in up:
            pass


def test_unpacker_should_not_reuse_map_after_hook_exception():
    seen = []

    def hook(obj):
        if b"bad" in obj:
            seen.append(obj)
            raise DummyException
        return obj

    up = Unpacker(object_hook=hook)
    up.feed(packb({b"key": {b"bad": b"spam"}}, use_bin_type=True))
    with raises(DummyException):
        up.unpack()
    (key,) = seen[0]
    if hasattr(sys, "getrefcount"):
        refcount = sys.getrefcount(key)
    # Bytes a corrupt parser context would splice into the released map,
    # dropping a reference to its key it does not own.
    up.feed(b"\xc0\xc0\xc0")
    for _ in up:
        pass
    assert seen[0] == {b"bad": b"spam"}
    if hasattr(sys, "getrefcount"):
        assert sys.getrefcount(key) == refcount


def test_unpacker_skip_error_keeps_unpacked_objects_alive():
    up = Unpacker()
    up.feed(packb([[b"spam"]], use_bin_type=True))
    obj = up.unpack()
    inner = obj[0]
    if hasattr(sys, "getrefcount"):
        refcount = sys.getrefcount(inner)
    up.feed(b"\x91\x91\xc1")  # fixarray(len=1) [ fixarray(len=1) [ (undefined tag) ] ]
    with raises(FormatError):
        up.skip()
    # Cleaning up the failed skip() must not release objects it never owned.
    if hasattr(sys, "getrefcount"):
        assert sys.getrefcount(inner) == refcount
    assert obj == [[b"spam"]]
