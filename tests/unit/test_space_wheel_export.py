"""Space requirements retain wheel hashes without enabling global pip hash mode."""
import pytest

from scripts.export_space_wheels import render_requirements


def wheel(name="example",version="1.0",tag="py3-none-any",digest="a"*64):
    return {"url":f"https://files.pythonhosted.org/packages/test/{name}-{version}-{tag}.whl",
            "hash":"sha256:"+digest}


def test_export_pins_linux_wheel_urls_and_embeds_reviewed_hashes():
    lock={"package":[
        {"name":"example","version":"1.0","wheels":[wheel()]},
        {"name":"win-only","version":"2.0","wheels":[wheel("win_only","2.0")]},
    ]}
    result=render_requirements(lock,'example==1.0\nwin-only==2.0; sys_platform == "win32"\n')
    assert "example @ https://files.pythonhosted.org/" in result
    assert "#sha256="+"a"*64 in result
    assert "--hash=" not in result and "--require-hashes" not in result
    assert "win-only" not in result
    assert "--only-binary=:all:" in result


def test_export_prefers_a_compatible_native_cpython312_wheel_over_other_platforms():
    lock={"package":[{"name":"example","version":"1.0","wheels":[
        wheel(tag="cp311-cp311-manylinux_2_28_x86_64",digest="b"*64),
        wheel(tag="cp312-cp312-win_amd64",digest="c"*64),
        wheel(tag="cp312-cp312-manylinux_2_28_x86_64",digest="d"*64),
    ]}]}
    assert "#sha256="+"d"*64 in render_requirements(lock,"example==1.0")


@pytest.mark.parametrize("kind",["missing_wheel","unhashed","wrong_host","wrong_name","wrong_version"])
def test_export_refuses_incomplete_or_untrusted_artifacts(kind):
    value=wheel()
    if kind=="missing_wheel":
        value=wheel(tag="cp311-cp311-win_amd64")
    if kind=="unhashed":
        value["hash"]=""
    if kind=="wrong_host":
        value["url"]=value["url"].replace("files.pythonhosted.org","untrusted.invalid")
    if kind=="wrong_name":
        value=wheel(name="different")
    if kind=="wrong_version":
        value=wheel(version="2.0")
    with pytest.raises(ValueError):
        render_requirements({"package":[{"name":"example","version":"1.0","wheels":[value]}]},
                            "example==1.0")


def test_export_does_not_accept_ranges_or_mutable_extra_requirement_files():
    for pin in ["example>=1.0","-r secret-requirements.txt","example @ https://untrusted.invalid/x.whl"]:
        with pytest.raises(ValueError):
            render_requirements({"package":[]} ,pin)
