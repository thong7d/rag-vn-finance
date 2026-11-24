"""Native runtime must keep TLS/FTS behavior after the Debian security migration."""
from tests.operational.test_runtime_image import (
    docker, report_from, runtime_container as runtime_container, runtime_image as runtime_image,
)


NATIVE_PROBE = r'''
import json,platform,sqlite3,ssl
context=ssl.create_default_context()
with sqlite3.connect(":memory:") as connection:
    connection.execute("CREATE VIRTUAL TABLE search USING fts5(chunk_id UNINDEXED, tokens, tokenize='unicode61 remove_diacritics 0')")
    connection.executemany("INSERT INTO search VALUES (?,?)",[
        ("bank","lãi suất ngân hàng"),("company","lợi nhuận doanh nghiệp"),
    ])
    hits=connection.execute("SELECT chunk_id FROM search WHERE search MATCH ? ORDER BY bm25(search),chunk_id",('"ngân" OR "hàng"',)).fetchall()
release=platform.freedesktop_os_release()
print(json.dumps({
    "os_id":release["ID"],"os_version":release["VERSION_ID"],
    "python":platform.python_version(),"sqlite":sqlite3.sqlite_version_info,
    "fts_hits":[row[0] for row in hits],"openssl":ssl.OPENSSL_VERSION,
    "tls_minimum":context.minimum_version.name,
    "tls_peer_verification":context.verify_mode==ssl.CERT_REQUIRED,
    "tls_hostname_verification":context.check_hostname,
    "trusted_ca_count":context.cert_store_stats()["x509_ca"],
}))
'''


def test_trixie_preserves_native_fts_and_verified_tls(runtime_container):
    report = report_from(docker("exec", runtime_container, "python", "-c", NATIVE_PROBE))
    assert report["os_id"] == "debian" and report["os_version"] == "13"
    assert report["python"] == "3.11.18"
    assert tuple(report["sqlite"]) >= (3, 46, 1)
    assert report["fts_hits"] == ["bank"]
    assert report["tls_peer_verification"] and report["tls_hostname_verification"]
    assert report["tls_minimum"] in {"TLSv1_2", "TLSv1_3"}
    assert report["trusted_ca_count"] > 0
