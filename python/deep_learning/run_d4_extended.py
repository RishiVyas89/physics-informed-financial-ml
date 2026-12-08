"""Apply the separately authorized wall-clock extension without changing fit code or archive signatures."""
import argparse
import json
import run_d4

original_settings=run_d4.settings


def extended_settings():
    p,signature,original_deadline=original_settings()
    extension=json.loads((run_d4.OUT/"d4_extension.json").read_text(encoding="utf-8-sig"))
    assert extension["overall_hours"]==36 and extension["frozen_protocol_sha256"]==run_d4.APPROVED
    return p,signature,original_deadline+(36-8)*3600


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("mode",choices=["train","verify","audit","clean"])
    run_d4.settings=extended_settings
    run_d4.process(parser.parse_args().mode)
