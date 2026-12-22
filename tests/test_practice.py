import pytest

def add(a, b):
    return a+b

def test_add():
    assert add(2,3)==5

def test_divide_by_zero():
    with pytest.raises(ZeroDivisionError):
        10/0

@pytest.mark.parametrize("a, b, expected",[(1,1,2),(0,0,0),(-1,1,0)])
def test_add_many(a, b, expected):
    assert add(a,b)==expected

