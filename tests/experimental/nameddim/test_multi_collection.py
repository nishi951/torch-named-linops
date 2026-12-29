import pytest
from torchlinops.experimental.nameddim import MultiCollection, IndexedSet


class TestIndexedSet:
    def test_basic(self):
        iset = IndexedSet()
        iset.add("a")
        assert "a" in iset
        assert len(iset) == 1

        iset.add("b")
        assert "b" in iset
        assert len(iset) == 2

        iset.add("a")
        assert len(iset) == 2  # Does not increase size of set

        iset.add("c")

        assert iset[0] == "a"
        assert iset[1] == "b"
        assert iset.index("b") == 1
        assert iset.index("c") == 2

        iset.delete("b")
        assert "b" not in iset

        iset2 = IndexedSet(["a", "c"])
        assert iset == iset2

    def test_delete_nonexistent_element(self):
        iset = IndexedSet()
        assert iset.delete("blah") is None

    def test_equality_with_different_type(self):
        iset = IndexedSet()
        assert iset != "not an indexed set"

    def test_repr(self):
        alist = ["p", "q", "r"]
        assert all(a in str(IndexedSet(alist)) for a in alist)


class TestMultiCollection:
    def test_basic(self):
        coll = MultiCollection(str)
        coll.add("foo", ("a", "b", "c"))
        assert coll["foo"] == ("a", "b", "c")

        coll.add("bar", "c")
        coll.add("baz", {"b": "some_thing", "d": "other_thing"})

        coll.update_value("c", "e")

        assert coll["bar"] == "e"
        assert coll["foo"] == ("a", "b", "e")

        coll.update_value("b", "a")
        assert coll["foo"] == ("a", "a", "e")
        assert coll["baz"] == {"a": "some_thing", "d": "other_thing"}

        coll.update_value("d", "a")
        assert coll["foo"] == ("a", "a", "e")
        assert coll["baz"] == {"a": "other_thing"}

        coll.update_value_with_values("e", ["f", "g"])
        assert coll["foo"] == ("a", "a", "f", "g")

        # assert list(coll.values) == ["a", "f", "g"]
        assert coll.used_by == {
            0: set(("foo", "baz")),
            1: set(("foo", "bar")),
            2: set(("foo", "bar")),
        }

        coll.update_value_with_values("a", ["b", "c"])
        assert coll["foo"] == ("b", "c", "b", "c", "f", "g")
        assert coll["baz"] == {"b": "other_thing", "c": "other_thing"}

    def test_list_vs_tuple(self):
        coll = MultiCollection(str)
        coll.add("foo", ["a", "b", "c"])
        coll.add("bar", ("a", "b", "c"))

        assert isinstance(coll["foo"], list)
        assert isinstance(coll["bar"], tuple)

        coll.update_value("b", "d")
        assert isinstance(coll["foo"], list)
        assert isinstance(coll["bar"], tuple)
        assert coll["bar"] == tuple(coll["foo"])

    def test_identity_update(self):
        coll = MultiCollection(str)
        coll.add("foo", ("a", "b", "c"))
        before = list(coll.values)
        coll.update_value("b", "b")
        after = list(coll.values)
        assert before == after

    def test_errors(self):
        coll = MultiCollection(str)
        coll.add("foo", ("a", "b"))
        with pytest.raises(ValueError, match="already"):
            coll.add("foo", ("c", "d"))

        with pytest.raises(TypeError, match="expected"):
            coll.add("bar", 1)

        with pytest.raises(TypeError, match="expected"):
            coll.add("bar", ("c", 2))

        coll.add("bar", "c")
        with pytest.raises(TypeError, match="singleton"):
            coll.update_value("c", ["d", "e"])

        with pytest.raises(KeyError, match="replace"):
            coll.update_value("d", "f")

        with pytest.raises(KeyError):
            coll.update_value_with_values("f", ["g", "h"])

        with pytest.raises(TypeError, match="expected"):
            coll.update_value_with_values("a", [1, 2])

    def test_nonexistent_update_regression(self):
        with pytest.raises(KeyError, match="replace"):
            MultiCollection(str).update_value("zz", "zz")

    def test_length_zero_update(self):
        mc = MultiCollection(str)
        mc.add("seq", ("a",))
        mc.update_value_with_values("a", [])
        assert mc["seq"] == tuple()
