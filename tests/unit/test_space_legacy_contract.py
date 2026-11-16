"""Exercise the actual legacy handler without loading Torch/Gradio on the test host."""
import ast
from pathlib import Path

import numpy as np
import pytest


@pytest.fixture
def legacy_handler():
    tree=ast.parse(Path("embedding_space/app.py").read_text(encoding="utf-8"))
    node=next(item for item in tree.body if isinstance(item,ast.FunctionDef) and item.name=="encode_text")
    calls=[]
    def tokenizer(text,**options):
        calls.append(("tokenize",text,options))
        return {"fixture_text":text}
    def pool(batch,normalized):
        calls.append(("pool",batch,normalized))
        vector=np.array([3.0,4.0],dtype=np.float32)
        if normalized:
            vector=vector/np.linalg.norm(vector)
        return vector.tolist()
    namespace={"tokenizer":tokenizer,"pooled_vector":pool,"MAX_LENGTH":512}
    exec(compile(ast.Module(body=[node],type_ignores=[]),"embedding_space/app.py","exec"),namespace)
    return namespace["encode_text"],calls


def test_legacy_nonempty_vector_stays_unit_normalized_like_the_original_model_pipeline(legacy_handler):
    encode,calls=legacy_handler
    vector=np.asarray(encode(" question "),dtype=np.float32)
    assert abs(float(np.linalg.norm(vector.astype(np.float64)))-1.0)<1e-6
    assert calls[0][1]=="query: question"


@pytest.mark.parametrize("text",[""," ","\n"])
def test_empty_legacy_input_never_calls_the_gpu(legacy_handler,text):
    encode,calls=legacy_handler
    assert encode(text)==[]
    assert calls==[]


@pytest.mark.parametrize("text",["query: question","passage: source"])
def test_legacy_explicit_prefix_is_preserved(legacy_handler,text):
    encode,calls=legacy_handler
    encode(" "+text+" ")
    assert calls[0][1]==text
